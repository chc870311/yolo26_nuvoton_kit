#!/usr/bin/env python
"""Prune a YOLO26 checkpoint and write an FP32 checkpoint ready for fine-tuning.

    python scripts/prune.py --weights best.pt --out pruned.pt --ratio 0.3

Steps: load -> _v2 transform (split-free modules, needed for pruning) -> prune ->
optional activation swap -> save.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Import yolo26_prune from this repo's src/ rather than from any installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import torch
import torch_pruning as tp
import ultralytics
from ultralytics.nn.tasks import load_checkpoint

from yolo26_prune import (
    accumulate_detection_grads,
    assert_one2many_alive,
    build_ignored_layers,
    build_pruner,
    count_activations,
    force_quantum,
    install_tracing_forward,
    layer_widths,
    remove_tracing_forward,
    replace_with_v2,
    swap_silu_to,
)


def save_ckpt(model, path: Path, train_args: dict) -> None:
    """Save the whole model in FP32 with train_args (which carries imgsz)."""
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
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratio", type=float, default=0.30,
                    help="channel pruning ratio; 0 = transform + activation swap only, which "
                         "gives an unpruned model the same graph as a pruned one")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--head-mode", choices=["frozen", "dw_free", "intermediates"], default="frozen")
    ap.add_argument("--round-to", type=int, default=1,
                    help="round every pruned layer's channel count to a multiple of this")
    ap.add_argument("--act", choices=["silu", "relu6", "relu", "tanh", "hardswish", "leakyrelu"],
                    default="silu",
                    help="activation to replace SiLU with, after pruning")
    ap.add_argument("--relu6", action="store_true", help="deprecated alias for --act relu6")
    ap.add_argument("--importance",
                    choices=["magnitude", "taylor", "taylor_bnfix", "lamp", "activation"],
                    default="lamp",
                    help="channel importance criterion: magnitude (weight norm), lamp (normalized "
                         "weight norm), taylor (|w * dL/dw| on the detection loss), taylor_bnfix "
                         "(taylor including the BatchNorm term), activation (mean |x| on "
                         "calibration data)")
    ap.add_argument("--force-quantum", action="store_true",
                    help="after pruning, reduce to exactly --round-to channels any group that was "
                         "left unpruned because its kept width rounded to 0")
    ap.add_argument("--protect-front", type=int, default=0, metavar="K",
                    help="do not prune the convs in the first K backbone blocks")
    ap.add_argument("--calib-data", default="configs/coco.yaml")
    ap.add_argument("--calib-batches", type=int, default=32)
    ap.add_argument("--calib-batch", type=int, default=16)
    ap.add_argument("--calib-device", default="cuda:0")
    ap.add_argument("--skip-v2", action="store_true",
                    help="input is already _v2-transformed")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    example = torch.randn(1, 3, args.imgsz, args.imgsz)

    model, _ = load_checkpoint(args.weights)
    model = model.float().cpu().eval()
    # Saved checkpoints have requires_grad=False; the dependency graph is traced through
    # autograd, so without gradients nothing would be pruned.
    for prm in model.parameters():
        prm.requires_grad_(True)
    assert_one2many_alive(model, where="prune start")
    m0, p0 = tp.utils.count_ops_and_params(model, example)
    print(f"in : {args.weights}   {p0/1e6:.4f} M params  {m0/1e9:.4f} GMACs @{args.imgsz}")

    if not args.skip_v2:
        print(f"_v2 transform: {replace_with_v2(model)}")
    model.eval()

    # Widths before pruning, used by the alignment check and --force-quantum.
    root_widths = {n: m.out_channels for n, m in model.named_modules()
                   if isinstance(m, torch.nn.Conv2d)}

    # --force-quantum: prune a copy with round_to=1 to find the widths each group would
    # get without rounding.
    wanted_widths: dict[str, int] = {}
    if args.force_quantum and args.ratio > 0:
        assert args.importance == "magnitude", (
            "--force-quantum takes its reference from a round_to=1 magnitude re-prune; running it "
            f"with --importance {args.importance} would compare two different rankings")
        ref = deepcopy(model)
        for prm in ref.parameters():
            prm.requires_grad_(True)
        ref_ignored = build_ignored_layers(ref, head_mode=args.head_mode,
                                           protect_front=args.protect_front)
        install_tracing_forward(ref)
        ref_pruner = build_pruner(ref, example, ref_ignored, pruning_ratio=args.ratio,
                                  round_to=1, importance="magnitude")
        ref_pruner.step()
        remove_tracing_forward(ref)
        wanted_widths = {n: m.out_channels for n, m in ref.named_modules()
                         if isinstance(m, torch.nn.Conv2d)}
        narrow = {n: w for n, w in wanted_widths.items()
                  if w < args.round_to and root_widths.get(n, 0) > args.round_to}
        print(f"force_quantum reference (round_to=1 @ratio {args.ratio}): "
              f"{len(narrow)} group(s) want fewer than {args.round_to} channels: "
              + ", ".join(f"{n.split('.', 1)[1]}={w}" for n, w in sorted(narrow.items())))
        del ref, ref_pruner

    if args.ratio > 0:
        ignored = build_ignored_layers(model, head_mode=args.head_mode,
                                       protect_front=args.protect_front)
        install_tracing_forward(model)
        pruner = build_pruner(model, example, ignored, pruning_ratio=args.ratio,
                             round_to=args.round_to, importance=args.importance)
        n_groups = len(list(pruner.DG.get_all_groups(
            ignored_layers=pruner.ignored_layers, root_module_types=pruner.root_module_types)))
        assert n_groups > 0, (
            "DepGraph found 0 prunable groups -- the traced graph is broken (check requires_grad)"
        )
        print(f"  DepGraph: {len(pruner.DG.module2node)} nodes, {n_groups} prunable groups")
        # The graph is built; restore the normal forward so the Taylor pass sees the real loss.
        remove_tracing_forward(model)
        if args.importance in ("taylor", "taylor_bnfix"):
            model = accumulate_detection_grads(
                model, args.calib_data, args.imgsz, n_batches=args.calib_batches,
                batch=args.calib_batch, device=args.calib_device)
        if args.importance == "activation":
            # Run calibration images through the model while the importance hooks are active.
            import torch as _t
            from ultralytics.cfg import get_cfg
            from ultralytics.data.build import build_dataloader, build_yolo_dataset
            from ultralytics.data.utils import check_det_dataset
            from ultralytics.utils import DEFAULT_CFG
            _cfg = get_cfg(DEFAULT_CFG, {"imgsz": args.imgsz, "task": "detect", "mode": "train",
                                         "data": args.calib_data, "batch": args.calib_batch,
                                         "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0,
                                         "scale": 0.0, "translate": 0.0, "fliplr": 0.0,
                                         "erasing": 0.0})
            _info = check_det_dataset(args.calib_data)
            _ds = build_yolo_dataset(_cfg, _info["train"], args.calib_batch, _info,
                                     mode="val", rect=False, stride=32)
            _dl = build_dataloader(_ds, args.calib_batch, 8, shuffle=True, rank=-1)
            _dev = args.calib_device
            model = model.to(_dev).eval()
            seen = 0
            with pruner.importance.compute_importance(model):
                with _t.no_grad():
                    for i, b in enumerate(_dl):
                        if i >= args.calib_batches:
                            break
                        model(b["img"].to(_dev).float() / 255)
                        seen += b["img"].shape[0]
            model = model.cpu().eval()
            got = sum(1 for m in model.modules() if hasattr(m, "_importance"))
            print(f"  activation: E[|x|] over {seen} images; {got} layers carry _importance")
            assert got > 0, ("ActivationImportance installed no scores -- the hooks never "
                             "fired, so step() would rank on an empty signal")
        pruner.step()
        if args.importance == "taylor_bnfix":
            # Check that the BatchNorm term actually changed some scores (counters are
            # filled during step()).
            imp = pruner.importance
            print(f"  taylor_bnfix: BN term changed {imp.n_changed}/{imp.n_groups} group scores")
            assert imp.n_changed > 0, (
                f"taylor_bnfix scored {imp.n_groups} groups and the BN term changed NONE of "
                "them, so the BN-term patch (BNFixedGroupTaylor in yolo26_prune/pruner.py) is "
                "not doing anything.  Check whether "
                "torch_pruning.pruner.function.prune_groupnorm_out_channels still exists and "
                "whether torch_pruning's importance.py still compares against it.")
        del pruner
        assert_one2many_alive(model, where="after prune")
        if args.force_quantum:
            # force_quantum builds its own dependency graph, which needs the tracing forward.
            install_tracing_forward(model)
            forced = force_quantum(model, example, args.round_to, root_widths,
                                   wanted_widths, ignored)
            remove_tracing_forward(model)
            assert_one2many_alive(model, where="after force_quantum")
            assert forced, (
                "--force-quantum was requested but no cliff-skipped group exists at this ratio; "
                "that makes this run identical to one without --force-quantum -- do not spend a "
                "fine-tune budget on it")
            print(f"force_quantum: {len(forced)} group(s) taken down to the quantum "
                  f"({sum(a - b for _, a, b in forced)} channels the cliff was holding)")
        print(f"pruned {args.ratio:.0%} channels (head-mode={args.head_mode}, "
              f"round_to={args.round_to}, importance={args.importance})")
    else:
        print("ratio=0: no pruning, _v2 transform (+ activation swap) only")

    m1, p1 = tp.utils.count_ops_and_params(model, example)
    assert args.ratio <= 0 or p1 < p0, (
        f"ratio={args.ratio} but nothing was removed ({p0/1e6:.4f}M -> {p1/1e6:.4f}M). "
        "Pruning failed silently; do NOT spend a fine-tune budget on this checkpoint."
    )
    # MAC reduction does not predict NPU latency; use Vela's cycle count for that.
    print(f"out: {p1/1e6:.4f} M params (-{(1-p1/p0)*100:.1f}%)  "
          f"{m1/1e9:.4f} GMACs (-{(1-m1/m0)*100:.1f}%)  "
          f"MAC ratio {m0/m1:.2f}x (NOT a speed-up -- compile and read Vela cycles)")

    act = "relu6" if args.relu6 else args.act
    if act != "silu":
        n = swap_silu_to(model, act)
        print(f"activations: swapped {n} SiLU -> {act}   now {count_activations(model)}")

    with torch.no_grad():
        y = model(example)
    y0 = y[0] if isinstance(y, (list, tuple)) else y
    print(f"forward check: OK, output {tuple(y0.shape)}")

    widths = layer_widths(model)
    # Convs originally narrower than round_to cannot be aligned and are exempt.
    exempt = [(n, c) for n, i, c in widths
              if c % args.round_to and root_widths.get(n, 0) < args.round_to]
    bad = [(n, c) for n, i, c in widths
           if c % args.round_to and root_widths.get(n, 0) >= args.round_to
           and c not in (4, model.model[-1].nc)]
    assert not bad, f"widths not aligned to {args.round_to}: {bad[:5]}"
    print(f"widths: {len(widths)} convs, all aligned to {args.round_to}"
          + (f" except {len(exempt)} narrower than {args.round_to} "
             f"(cannot be: {exempt[:3]})" if exempt else "")
          + f"; stem {widths[0][1]} -> {widths[0][2]}")

    save_ckpt(model, out, {"imgsz": args.imgsz, "task": "detect", "data": "configs/coco.yaml",
                           "prune_ratio": args.ratio, "head_mode": args.head_mode,
                           "round_to": args.round_to, "act": act,
                           "importance": args.importance,
                           "src": str(args.weights)})


if __name__ == "__main__":
    main()
