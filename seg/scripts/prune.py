#!/usr/bin/env python
"""Prune a YOLO26-seg checkpoint and write an FP32 checkpoint ready for fine-tuning.

Copied from the detection project (yolo26_prune/scripts/prune.py); the pipeline and every
guard in it are unchanged.  What differs is the task ("segment"), the dataset, and the
width-alignment whitelist, which must now also admit nm=32 mask coefficients.

Pipeline:  load -> _v2 transform -> prune -> (optional) SiLU->ReLU6 -> save

Ordering matters:
  * ``_v2`` first, because DepGraph cannot prune a chunk()'d conv.
  * activation swap AFTER pruning: GroupMagnitudeImportance scores weights only, so the
    activation is irrelevant to what gets removed, and doing both before one fine-tune
    lets a single budget repair both perturbations.  Record the mAP after the swap but
    before fine-tuning separately, or you cannot attribute the recovery.

Saves FP32 with ``train_args`` -- see yolo26_prune.patches.no_half for why half precision
destroys a pruned model, and note that a checkpoint without ``train_args`` loses imgsz,
which later breaks both export calibration and the distillation dummy forward.
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import torch
import torch_pruning as tp
import ultralytics
from ultralytics.nn.tasks import load_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yolo26_seg import (
    assert_uniform_recipe,
    accumulate_detection_grads,
    assert_one2many_alive,
    build_ignored_layers,
    build_pruner,
    count_activations,
    install_tracing_forward,
    layer_widths,
    remove_tracing_forward,
    replace_with_v2,
    swap_silu_to,
)


def save_ckpt(model, path: Path, train_args: dict) -> None:
    """FP32, whole-module pickle, with train_args attached."""
    torch.save(
        {
            "model": deepcopy(model).float(),
            "train_args": train_args,
            "date": datetime.now().isoformat(),
            "version": ultralytics.__version__,
        },
        path,
    )
    print(f"  saved {path}  ({path.stat().st_size/1e6:.2f} MB, FP32)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/train/seg320_hardswish/weights/best.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratio", type=float, default=0.30,
                    help="channel pruning ratio; 0 = transform + activation swap only, which "
                         "is how the unpruned control group gets the same graph as A and B")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--head-mode",
                    choices=["frozen", "dw_free", "intermediates", "dw_free_strict",
                             "dw_free_proto"], default="dw_free_proto",
                    help="kit default dw_free_proto.  NOTE this differs from the detect "
                         "side's frozen, deliberately: on a segmentation head frozen also "
                         "freezes the prototype branch, including the ConvTranspose2d whose "
                         "output is the largest tensor in the model -- that is where "
                         "dw_free's SRAM advantage comes from.  dw_free_proto is the arm "
                         "this project ships and measured.")
    ap.add_argument("--keep-stem", action="store_true",
                    help="never prune model.0 / model.1.  Forcing requires_grad (below) makes the "
                         "traced graph complete, and a side effect is that the first two backbone "
                         "convs join prunable groups and get halved at ANY ratio (16->8, 32->16, even "
                         "at 5%%).  Detection measured -0.025 INT8 mAP from that at equal parameters, "
                         "with no SRAM saving since Vela pads activations to 16 channels.  Off by "
                         "default so every existing result stays reproducible.")
    ap.add_argument("--round-to", type=int, default=1,
                    help="kit default 1.  The hardware storage quantum is 16, not 8, so 8 "
                         "carries the rounding-cliff risk without buying SRAM; 1 cannot hit "
                         "the cliff at all.  Use 16 if you are optimising SRAM, and measure "
                         "it yourself -- its reachability floor is higher.")
    ap.add_argument("--act", choices=["silu", "relu6", "relu", "tanh", "hardswish", "leakyrelu"],
                    default="silu",   # the seg baselines are already trained WITH hardswish,
                                      # so the default here is "change nothing"
                    help="activation to swap SiLU for, AFTER pruning (importance scores weights, "
                         "not activations, so the order is free and one fine-tune repairs both). "
                         "Ethos-U55 cost, measured on the dense model @320: silu 61.50 ms "
                         "(LOGISTIC+MUL = two ops), hardswish 41.17 ms (one NPU op), "
                         "relu6 32.10 ms (fused into the conv, zero cost).")
    ap.add_argument("--relu6", action="store_true", help="deprecated alias for --act relu6")
    # ⚠️ "taylor" is GroupTaylorImportance, which SKIPS BatchNorm (verified in this env
    # 2026-10-10): importance.py:507 comments "# BN" but tests prune_groupnorm_out_channels, and a
    # BatchNorm layer's prune_fn is a different bound method, so gamma*grad never contributes.  Our
    # model has 143 BN layers over 162 convs, so almost every group is affected -- group scores move
    # a median 3.2% (detection's intervention measurement).  Call it "conv-term-only Taylor" in any
    # write-up, not group Taylor.  NOT fixed on purpose: fixing it would make our arms
    # incomparable with detection's 24 Taylor runs.  See RESULTS.md 5.29.  "magnitude" is
    # unaffected -- GroupMagnitudeImportance tests the correct function -- and that is what ships.
    ap.add_argument("--importance", choices=["magnitude", "taylor", "lamp"], default="lamp",
                    help="taylor scores |w * dL/dw| on the real detection loss -- but see the "
                         "comment above: this version's Taylor drops the BatchNorm term, so it "
                         "is not Isomorphic Pruning's criterion; magnitude scores weights alone")
    ap.add_argument("--calib-data", required=True,
                    help="dataset yaml used only to shape the pruning example input")
    ap.add_argument("--calib-batches", type=int, default=32)
    ap.add_argument("--calib-batch", type=int, default=16)
    ap.add_argument("--calib-device", default="cuda:0")
    ap.add_argument("--allow-nonuniform-root", action="store_true",
                    help="prune from a baseline that does NOT match the uniform recipe. Only "
                         "for experiments measuring the root's own effect -- see DECISIONS.md")
    ap.add_argument("--skip-v2", action="store_true",
                    help="input is already _v2 (iterative rounds after the first)")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    example = torch.randn(1, 3, args.imgsz, args.imgsz)

    # THE RULE: a pruning experiment is a difference against its root, so the root has to
    # have been trained with the uniform recipe.  Checked here because this is the single
    # gate every pruning experiment passes through.
    #
    # --allow-nonuniform-root exists for exactly one purpose: measuring what the rule's
    # premise is worth.  The rule assumes the root's own training settings do not change the
    # conclusions drawn downstream, and testing that assumption necessarily means pruning
    # from a root that violates it.  Anything else that sets this flag is defeating the guard
    # rather than using it.
    if args.allow_nonuniform_root:
        print("WARNING: --allow-nonuniform-root -- the root may NOT match the uniform recipe. "
              "Only valid for experiments that are measuring the root's effect itself.")
    else:
        assert_uniform_recipe(args.weights, where="prune.py")

    model, _ = load_checkpoint(args.weights)
    model = model.float().cpu().eval()
    # strip_optimizer() leaves every parameter with requires_grad=False.  DepGraph builds its
    # dependency graph by walking grad_fn backwards from the output, so with no gradients the
    # traced graph collapses to a single node, get_all_groups() yields nothing, and step() then
    # prunes NOTHING -- silently, with no error and a happy-looking "-0.0%" log line.
    # Round 1 only escaped this by accident: replace_with_v2() builds fresh Conv modules whose
    # parameters default to requires_grad=True, which was enough to keep the graph connected.
    for prm in model.parameters():
        prm.requires_grad_(True)
    assert_one2many_alive(model, where="prune start")
    m0, p0 = tp.utils.count_ops_and_params(model, example)
    print(f"in : {args.weights}   {p0/1e6:.4f} M params  {m0/1e9:.4f} GMACs @{args.imgsz}")

    if not args.skip_v2:
        print(f"_v2 transform: {replace_with_v2(model)}")
    model.eval()
    # Captured AFTER _v2 (which renames cv1 -> cv0+cv1) so the names match the post-prune
    # widths, and before step().  Used by the alignment check: a layer that was already
    # narrower than round_to cannot satisfy the alignment and must not be flagged.
    widths_before = layer_widths(model)

    if args.ratio > 0:
        ignored = build_ignored_layers(model, head_mode=args.head_mode)
        if args.keep_stem:
            ignored += [model.model[0], model.model[1]]
        install_tracing_forward(model)
        pruner = build_pruner(model, example, ignored, pruning_ratio=args.ratio,
                             round_to=args.round_to, importance=args.importance)
        n_groups = len(list(pruner.DG.get_all_groups(
            ignored_layers=pruner.ignored_layers, root_module_types=pruner.root_module_types)))
        assert n_groups > 0, (
            "DepGraph found 0 prunable groups -- the traced graph is broken (check requires_grad)"
        )
        print(f"  DepGraph: {len(pruner.DG.module2node)} nodes, {n_groups} prunable groups")
        # The graph is already built, so the tracing forward has done its job.  Drop it BEFORE
        # the Taylor backward pass -- that pass needs the real forward to reach the real
        # detection loss, and leaving it installed would backprop through 12 bare feature maps.
        remove_tracing_forward(model)      # MUST happen before ModelEMA deepcopies the model
        if args.importance == "taylor":
            model = accumulate_detection_grads(
                model, args.calib_data, args.imgsz, n_batches=args.calib_batches,
                batch=args.calib_batch, device=args.calib_device)
        pruner.step()
        del pruner
        assert_one2many_alive(model, where="after prune")
        print(f"pruned {args.ratio:.0%} channels (head-mode={args.head_mode}, "
              f"round_to={args.round_to}, importance={args.importance})")
    else:
        print("ratio=0: no pruning, _v2 transform (+ activation swap) only")

    m1, p1 = tp.utils.count_ops_and_params(model, example)
    assert args.ratio <= 0 or p1 < p0, (
        f"ratio={args.ratio} but nothing was removed ({p0/1e6:.4f}M -> {p1/1e6:.4f}M). "
        "Pruning failed silently; do NOT spend a fine-tune budget on this checkpoint."
    )
    # "MAC ratio", NOT "speed-up": this is arithmetic on multiply-accumulates and it does not
    # predict latency on this part.  Measured 2026-11-09 on matched COCO arms -- MACs overstate
    # the cycle cost on BOTH lines, and by wildly different factors: detection +31.2% MACs for
    # +4.7% Vela cycles (6.6x out), segmentation +26.9% MACs for +18.8% cycles (1.4x out).  The
    # U55 is not MAC-bound here, so for any latency claim compile it and read Vela's cycles.
    print(f"out: {p1/1e6:.4f} M params (-{(1-p1/p0)*100:.1f}%)  "
          f"{m1/1e9:.4f} GMACs (-{(1-m1/m0)*100:.1f}%)  MAC ratio {m0/m1:.2f}x "
          f"(NOT a speed-up -- compile and read Vela cycles)")

    act = "relu6" if args.relu6 else args.act
    if act != "silu":
        n = swap_silu_to(model, act)
        print(f"activations: swapped {n} SiLU -> {act}   now {count_activations(model)}")

    with torch.no_grad():
        y = model(example)
    # Segment.forward in eval returns ((preds, proto), raw_dict) -- deeper nesting than
    # Detect's, so unwrap until a tensor falls out rather than assuming a shape.
    y0 = y
    while isinstance(y0, (list, tuple)):
        y0 = y0[0]
    print(f"forward check: OK, first output {tuple(y0.shape)}")

    widths = layer_widths(model)
    head = model.model[-1]
    # Legitimate non-multiples of round_to: the box branch's 4*reg_max (4 for YOLO26), the
    # class count, and -- segmentation only -- nm mask coefficients / prototypes, all of
    # which are pinned by build_ignored_layers and must NOT be flagged.
    allowed = {4, 4 * head.reg_max, head.nc, getattr(head, "nm", None)} - {None}
    # A layer the UNPRUNED model already had below round_to can never satisfy the alignment --
    # it would have to grow.  model.2.m.0.cv1 is natively 8 channels, so --round-to 16 used to
    # die here even though the prune itself was fine (2026-10-08).  Untouched layers are
    # legitimate whatever their width; only widths this run CHOSE are held to the alignment.
    native = {n: c for n, _, c in widths_before}
    bad = [(n, c) for n, i, c in widths
           if c % args.round_to and c not in allowed and native.get(n) != c]
    assert not bad, f"widths not aligned to {args.round_to}: {bad[:5]}"
    print(f"widths: {len(widths)} convs, all aligned to {args.round_to}; "
          f"stem {widths[0][1]} -> {widths[0][2]}")

    save_ckpt(model, out, {"imgsz": args.imgsz, "task": "segment", "data": args.calib_data,
                           "prune_ratio": args.ratio, "head_mode": args.head_mode, "keep_stem": args.keep_stem,
                           "round_to": args.round_to, "act": act,
                           "importance": args.importance,
                           "src": str(args.weights)})


if __name__ == "__main__":
    main()
