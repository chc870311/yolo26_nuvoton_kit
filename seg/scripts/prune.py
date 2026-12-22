#!/usr/bin/env python
"""Prune a YOLO26-seg checkpoint and write an FP32 checkpoint ready for fine-tuning.

Steps: load -> _v2 transform -> prune -> optional activation swap -> save.

    python scripts/prune.py --weights best.pt --out pruned.pt --ratio 0.3 \
        --calib-data <dataset.yaml>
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
    ap.add_argument("--weights", required=True,
                    help="your root checkpoint, e.g. runs/train/myroot/weights/best.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratio", type=float, default=0.30,
                    help="channel pruning ratio; 0 = transform + activation swap only (an "
                         "unpruned model with the same graph as a pruned one)")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--head-mode",
                    choices=["frozen", "dw_free", "intermediates", "dw_free_strict",
                             "dw_free_proto"], default="dw_free_proto",
                    help="which head layers to protect from pruning; see "
                         "build_ignored_layers.  dw_free_proto leaves the prototype "
                         "branch prunable.")
    ap.add_argument("--keep-stem", action="store_true",
                    help="never prune the first two backbone layers (model.0 / model.1)")
    ap.add_argument("--round-to", type=int, default=1,
                    help="keep pruned widths a multiple of this value (1 = no rounding)")
    ap.add_argument("--act", choices=["silu", "relu6", "relu", "tanh", "hardswish", "leakyrelu"],
                    default="silu",   # silu = no swap
                    help="activation to replace SiLU with, after pruning.  Prefer train.py "
                         "--act so the weights are trained with it.")
    ap.add_argument("--relu6", action="store_true", help="deprecated alias for --act relu6")
    ap.add_argument("--importance", choices=["magnitude", "taylor", "lamp"], default="lamp",
                    help="channel importance: lamp (layer-normalised weight magnitude), "
                         "magnitude (weight L2), or taylor (|w * dL/dw| on the detection loss; "
                         "conv weights only, BatchNorm is not scored)")
    ap.add_argument("--calib-data", required=True,
                    help="dataset yaml, used for taylor gradients and stored in the checkpoint")
    ap.add_argument("--calib-batches", type=int, default=32)
    ap.add_argument("--calib-batch", type=int, default=16)
    ap.add_argument("--calib-device", default="cuda:0")
    ap.add_argument("--skip-v2", action="store_true",
                    help="input is already _v2 (iterative rounds after the first)")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    example = torch.randn(1, 3, args.imgsz, args.imgsz)

    model, _ = load_checkpoint(args.weights)
    model = model.float().cpu().eval()
    # Saved checkpoints have requires_grad=False, and the pruner needs gradients to trace
    # the graph; without them nothing would be pruned.
    for prm in model.parameters():
        prm.requires_grad_(True)
    assert_one2many_alive(model, where="prune start")
    m0, p0 = tp.utils.count_ops_and_params(model, example)
    print(f"in : {args.weights}   {p0/1e6:.4f} M params  {m0/1e9:.4f} GMACs @{args.imgsz}")

    if not args.skip_v2:
        print(f"_v2 transform: {replace_with_v2(model)}")
    model.eval()
    # Widths before pruning (after _v2, so layer names match), for the alignment check.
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
        # The graph is built; restore the normal forward before computing the loss or training.
        remove_tracing_forward(model)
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
    # MAC count does not predict latency on the NPU; use Vela's cycle count for that.
    print(f"out: {p1/1e6:.4f} M params (-{(1-p1/p0)*100:.1f}%)  "
          f"{m1/1e9:.4f} GMACs (-{(1-m1/m0)*100:.1f}%)  MAC ratio {m0/m1:.2f}x "
          f"(NOT a speed-up -- compile and read Vela cycles)")

    act = "relu6" if args.relu6 else args.act
    if act != "silu":
        n = swap_silu_to(model, act)
        print(f"activations: swapped {n} SiLU -> {act}   now {count_activations(model)}")

    with torch.no_grad():
        y = model(example)
    # The eval output is nested; unwrap to the first tensor.
    y0 = y
    while isinstance(y0, (list, tuple)):
        y0 = y0[0]
    print(f"forward check: OK, first output {tuple(y0.shape)}")

    widths = layer_widths(model)
    head = model.model[-1]
    # Fixed widths that need not be multiples of round_to: box, class count, mask coefficients.
    allowed = {4, 4 * head.reg_max, head.nc, getattr(head, "nm", None)} - {None}
    # Layers left at their original width are not checked.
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
