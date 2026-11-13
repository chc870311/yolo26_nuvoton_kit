#!/usr/bin/env python
"""Prune a YOLO26 checkpoint and write an FP32 checkpoint ready for fine-tuning.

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

import sys
from pathlib import Path

# 🔴 讓這支腳本「自己」定錨到同一個 repo 的 src/,不要依賴環境裡的 editable install。
# 沒有這一行的話,`import yolo26_prune` 會走 conda 環境的 .pth 檔,載到「另一個 repo」
# 的套件 —— 而那是靜默的:程式照跑、改動不生效,看起來像「我的修改只有部分效果」。
# 加了之後,忘記啟用對應環境也不再是無聲失敗。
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
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratio", type=float, default=0.30,
                    help="channel pruning ratio; 0 = transform + activation swap only, which "
                         "is how the unpruned control group gets the same graph as A and B")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--head-mode", choices=["frozen", "dw_free", "intermediates"], default="frozen")
    ap.add_argument("--round-to", type=int, default=1,
                    help="通道對齊量。預設 1:真正的硬體量子是 16 不是 8,所以 8 既有取整懸崖"
                         "的風險又買不到 SRAM;而 1 結構上踩不到懸崖(沒有量子可以掉下去),"
                         "而懸崖不留任何 log。要省 SRAM 請試 16 並自己量 —— 見 README")
    ap.add_argument("--act", choices=["silu", "relu6", "relu", "tanh", "hardswish", "leakyrelu"],
                    default="silu",
                    help="activation to swap SiLU for, AFTER pruning (importance scores weights, "
                         "not activations, so the order is free and one fine-tune repairs both). "
                         "Ethos-U55 cost, measured on the dense model @320: silu 61.50 ms "
                         "(LOGISTIC+MUL = two ops), hardswish 41.17 ms (one NPU op), "
                         "relu6 32.10 ms (fused into the conv, zero cost).")
    ap.add_argument("--relu6", action="store_true", help="deprecated alias for --act relu6")
    ap.add_argument("--importance",
                    choices=["magnitude", "taylor", "taylor_bnfix", "lamp", "activation"],
                    default="lamp",
                    help="taylor scores |w * dL/dw| on the real detection loss (what "
                         "Isomorphic Pruning actually uses, with cross-entropy, on ImageNet) "
                         "but see pitfall 27 -- its BN term is silently missing, which is why "
                         "taylor_bnfix exists (same criterion with BN gamma actually scored); "
                         "lamp normalises within each group so a layer always keeps a survivor; "
                         "activation scores a channel by E[|x|] measured on calibration data, "
                         "forward passes only -- the CNN analogue of activation-aware LLM "
                         "quantisation, and the direct test of whether the front matters "
                         "because its activations are large rather than because it is first; "
                         "magnitude scores weights alone and cannot tell what a channel is for")
    ap.add_argument("--force-quantum", action="store_true",
                    help="after pruning, take every group the CLIFF left at its original width "
                         "down to exactly --round-to. Isolates the alignment constraint from the "
                         "library's give-up behaviour; see force_quantum's docstring. The FLOOR "
                         "(a layer already as wide as the quantum) is arithmetic and stays.")
    ap.add_argument("--protect-front", type=int, default=0, metavar="K",
                    help="also freeze every conv in the first K backbone blocks. For the "
                         "intervention test of why round_to=8 beats round_to=1 -- NOT for "
                         "production runs. See build_ignored_layers' docstring.")
    ap.add_argument("--calib-data", default="configs/coco.yaml")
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

    # The widths BEFORE pruning, for the alignment check below.  A layer the unpruned model
    # already had narrower than round_to can never satisfy alignment (the only multiple of
    # round_to at or below it is 0, which would delete the layer), so it must be exempt --
    # but a layer PRUNED to below the quantum must not be, and only the pre-prune widths can
    # tell those apart.  Condition contributed by the hair-seg line, 2026-10-09; it is stricter
    # than keying the exemption on the FINAL width, which cannot distinguish the two cases.
    root_widths = {n: m.out_channels for n, m in model.named_modules()
                   if isinstance(m, torch.nn.Conv2d)}

    # --force-quantum needs to tell a CLIFF-skipped group from a layer the threshold simply never
    # touched, and those are indistinguishable in the pruned model (pitfall 20: step one only
    # produces candidates).  The discriminator pitfall 20 prescribes is a round_to=1 re-prune, so
    # take it here, on a pristine copy, BEFORE the real pruner mutates anything.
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
        # The graph is already built, so the tracing forward has done its job.  Drop it BEFORE
        # the Taylor backward pass -- that pass needs the real forward to reach the real
        # detection loss, and leaving it installed would backprop through 12 bare feature maps.
        remove_tracing_forward(model)      # MUST happen before ModelEMA deepcopies the model
        if args.importance in ("taylor", "taylor_bnfix"):
            model = accumulate_detection_grads(
                model, args.calib_data, args.imgsz, n_batches=args.calib_batches,
                batch=args.calib_batch, device=args.calib_device)
        if args.importance == "activation":
            # ActivationImportance exposes a context manager that installs forward hooks; the
            # calibration passes MUST happen inside it, and step() must run after the hooks have
            # written layer._importance.  Forward only -- no loss, no backward, so unlike the
            # Taylor path this does not need train() mode and cannot disturb BatchNorm.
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
            # ⚠️ This check MUST come after step(), not before: the counters are filled while
            # step() scores each group.  I wrote it before step() first and it would have
            # asserted 0/0 every time -- a "verification" that only ever fails is the same
            # class of mistake as pitfall 24's conditions that only ever succeed.
            #
            # Pitfall 27 is invisible to code review -- the comment says "# BN" and the branch
            # sits exactly where it belongs.  The only detection that works is counting how
            # often it runs, so BNFixedGroupTaylor scores every group both ways and counts the
            # ones that changed.  Zero means the patch did nothing: either torch-pruning fixed
            # the typo (patch is a no-op) or renamed the symbol (patch missed).  Either way we
            # must NOT ship an unfixed arm under the name "bnfix".
            imp = pruner.importance
            print(f"  taylor_bnfix: BN term changed {imp.n_changed}/{imp.n_groups} group scores")
            assert imp.n_changed > 0, (
                f"taylor_bnfix scored {imp.n_groups} groups and the BN term changed NONE of "
                "them, so the pitfall-27 patch is not doing anything.  Check whether "
                "torch_pruning.pruner.function.prune_groupnorm_out_channels still exists and "
                "whether importance.py still compares against it.")
        del pruner
        assert_one2many_alive(model, where="after prune")
        if args.force_quantum:
            # The tracing forward was removed before the Taylor pass; force_quantum needs its own
            # dependency graph, and building one against the real Detect.forward would trace the
            # decode tail (view/cat/topk) and produce a wrong graph -- pitfall 4's other half.
            install_tracing_forward(model)
            forced = force_quantum(model, example, args.round_to, root_widths,
                                   wanted_widths, ignored)
            remove_tracing_forward(model)
            assert_one2many_alive(model, where="after force_quantum")
            assert forced, (
                "--force-quantum was requested but no cliff-skipped group exists at this ratio; "
                "that makes this arm identical to the plain aligned arm -- do not spend a "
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
    # ⚠️ This used to print "speed-up {ratio}x" and that label was doing real damage: a MAC
    # ratio is NOT a latency prediction, and on this accelerator it overstates badly.  Measured
    # 2026-11-09 on a matched pair (rt=1, ratio 0.30, frozen, HardSwish, single output, only the
    # importance differing): MACs +31.2% but Vela cycles only +4.7% -- the MAC ratio overstates
    # the latency effect by 6.6x.  coco-seg measured 1.4x on the segmentation line, so the
    # overstatement is not even a constant that could be divided out.
    # The number is still useful; the WORD was the problem, because "speed-up" gets quoted as a
    # latency claim.  Both lines estimated speed from MACs for months because of this label.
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
    # A conv NARROWER than round_to cannot satisfy alignment at all: the only multiple of
    # round_to at or below its width is 0, which would delete the layer, so Torch-Pruning leaves
    # it untouched at its original width (the group-skip rule, CLAUDE.md pitfall 20).  Exempting
    # those is not a loosened check -- it is the only achievable one.
    # Found 2026-10-09 with --round-to 16: this graph has model.2.m.0.cv1 at 8 channels, so
    # "every width is a multiple of 16" is UNACHIEVABLE here and the old assertion made
    # round_to=16 impossible to run at all.  Widths at or above round_to are still checked
    # strictly, because for those an aligned non-zero width does exist.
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
