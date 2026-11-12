"""Torch-Pruning setup for YOLO26-seg.

Copied from the detection project (yolo26_prune/src/yolo26_prune/pruner.py).  ``build_pruner``
and ``layer_widths`` are unchanged -- the isomorphic + global group-L2 recipe and
``round_to=8`` carry over as-is.  Only ``build_ignored_layers`` needed segmentation work,
for the reason spelled out in its docstring: the mask coefficients and the prototypes are
multiplied OUTSIDE the graph, so DepGraph cannot see that their widths must match.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch_pruning as tp
from ultralytics.nn.modules import Detect, DWConv, Segment
from ultralytics.nn.modules.block import PSA, PSABlock

try:                                    # AAttn only exists in some versions
    from ultralytics.nn.modules.block import AAttn
    _ATTN_WHOLE = (PSA, AAttn)
except ImportError:                     # pragma: no cover
    _ATTN_WHOLE = (PSA,)

__all__ = ["build_ignored_layers", "build_pruner", "layer_widths"]


def build_ignored_layers(model: nn.Module, head_mode: str = "dw_free") -> list[nn.Module]:
    """Collect the modules Torch-Pruning must not use as pruning-group roots.

    ``head_mode`` -- measured on yolo26n @320, 30% channel ratio:

    ============== ============ =========== ===================================
    mode           params       MACs        head / neck effect
    ============== ============ =========== ===================================
    frozen         1.569 M      0.467 G     head safe, BUT neck outputs frozen
    dw_free        (see below)              head safe, neck prunable  <-- ship
    intermediates  1.370 M      0.401 G     box tower -> 8ch, cls tower -> 40ch
    ============== ============ =========== ===================================

    * ``"frozen"`` -- ignore the whole Detect.  Looks like the safe choice but has a
      side effect: ``cv3[i][0][0]`` is a **DWConv**, and a depthwise conv ties its input
      channels to its output channels, so it lands on the *out-channel* side of the
      group rooted at the neck output.  TP's ``get_all_groups`` drops an entire group if
      any out-channel member is ignored -- so freezing the whole head also freezes
      layers 16/19/22, i.e. the P3/P4/P5 neck outputs (64/128/256 channels).  Measured:
      those three stay at their original widths.

    * ``"dw_free"`` -- ignore every conv in the head EXCEPT the depthwise ones.  All head
      intermediate widths (c2=16, c3=80) are preserved, while the DWConvs are free to
      follow the neck, so layers 16/19/22 stay prunable.  Best of both.

    * ``"intermediates"`` -- ignore only the final 1x1 conv of each branch, as
      xuexiren/yolo-prune does.  Measured consequence at 30%: every scale's box tower
      first conv drops 16 -> 8, and P4's classification tower narrows to 40 channels
      feeding an 80-class output.  Kept for comparison, not recommended.

    Why PSABlock.attn is ALWAYS ignored, in every mode:
    ``Attention`` freezes ``num_heads`` / ``key_dim`` / ``head_dim`` as plain Python ints
    at construction and then does
    ``qkv.view(B, num_heads, key_dim*2 + head_dim, N)`` in forward.  Torch-Pruning
    reshapes the qkv conv weight but has no way to know those three ints must change with
    it, so any pruning there produces a shape error -- and ``self.scale = key_dim**-0.5``
    would be wrong even if you fixed the view by hand.  YOLOv8 never hit this because it
    has no attention at all; C2PSA/PSABlock arrived with YOLO11.

    Why PSABlock.attn is ALWAYS ignored, in both modes:
    ``Attention`` freezes ``num_heads`` / ``key_dim`` / ``head_dim`` as plain Python ints
    at construction and then does
    ``qkv.view(B, num_heads, key_dim*2 + head_dim, N)`` in forward.  Torch-Pruning
    reshapes the qkv conv weight but has no way to know those three ints must change with
    it, so any pruning there produces a shape error -- and ``self.scale = key_dim**-0.5``
    would be wrong even if you fixed the view by hand.  YOLOv8 never hit this because it
    has no attention at all; C2PSA/PSABlock arrived with YOLO11.

    Note on semantics: TP's ``get_all_groups`` drops an ENTIRE group if any member is in
    ``ignored_layers`` *on its out-channel side*.  Ignoring the whole Detect is still safe
    because the head's first convs consume neck outputs as *in*-channel dependencies,
    which do not trigger that rule -- so the neck still gets pruned and the head's input
    widths simply follow.
    """
    # Two dw_free variants, added 2026-09-14 to ask whether proto needs protecting at all
    # (RESULTS.md 5.9.6: dw_free's SRAM edge comes from proto.upsample being pruned by accident):
    #   dw_free_strict -- dw_free, but nn.ConvTranspose2d is frozen too, so proto.upsample is
    #                     protected like every other head conv.  Measures the accident's cost.
    #   dw_free_proto  -- dw_free, but every conv in proto that SHIPS is left prunable.  The pins
    #                     below still hold proto.cv3 (its width must equal cv4's nm) and
    #                     semseg[-1]; the rest of semseg stays frozen because it never reaches
    #                     the board, so pruning it would change nothing that is being compared.
    # Plain dw_free is unchanged.
    valid = {"frozen", "dw_free", "intermediates", "dw_free_strict", "dw_free_proto"}
    if head_mode not in valid:
        raise ValueError(f"head_mode must be one of {sorted(valid)}, got {head_mode!r}")

    ignored: list[nn.Module] = []
    n_detect = n_head_conv = n_attn = n_seg_pin = 0

    for m in model.modules():
        if isinstance(m, Detect):
            n_detect += 1
            if head_mode == "frozen":
                ignored.append(m)
            elif head_mode in ("dw_free", "dw_free_strict", "dw_free_proto"):
                dw_ids = {id(dw.conv) for dw in m.modules() if isinstance(dw, DWConv)}
                # nn.Conv2d only -- so proto.upsample, an nn.ConvTranspose2d (NOT a Conv2d
                # subclass), is never ignored and gets pruned (64 -> 40 at ratio 0.30).  That was
                # an accident, but keep it: its output is the largest tensor in the model (80x80
                # at 320), and pruning it is where dw_free's SRAM advantage over frozen on
                # segmentation comes from -- 662 vs 785 KiB at equal Flash with HardSwish, 48.0 vs
                # 52.2 ms, at no measurable accuracy cost.  Do not "fix" this by widening the
                # isinstance.  Detection's head has no transposed conv, so it never sees this.
                kinds = ((nn.Conv2d, nn.ConvTranspose2d) if head_mode == "dw_free_strict"
                         else (nn.Conv2d,))
                free_ids: set[int] = set()
                proto = getattr(m, "proto", None)
                if head_mode == "dw_free_proto" and proto is not None:
                    semseg = getattr(proto, "semseg", None)
                    keep = {id(x) for x in semseg.modules()} if semseg is not None else set()
                    free_ids = {id(x) for x in proto.modules() if id(x) not in keep}
                for sub in m.modules():
                    if isinstance(sub, kinds) and id(sub) not in dw_ids and id(sub) not in free_ids:
                        ignored.append(sub)
                        n_head_conv += 1
            else:
                for attr in ("cv2", "cv3", "cv4", "one2one_cv2", "one2one_cv3", "one2one_cv4"):
                    branch = getattr(m, attr, None)
                    if branch is None:
                        continue
                    for block in branch:
                        # cv3 is a nested Sequential; [-1] is the final Conv2d either way
                        ignored.append(block[-1] if isinstance(block, nn.Sequential) else block)
                        n_head_conv += 1

            # ---- SEGMENTATION-ONLY PINS, applied in EVERY mode -----------------------
            # "frozen" and "dw_free" already sweep these up, but "intermediates" does not,
            # and the failure it produces is silent, so pin them explicitly.
            #
            # The mask is `sigmoid(coef @ proto)`: cv4 emits nm=32 coefficients per anchor
            # and proto.cv3 emits nm=32 prototype planes, and the two are multiplied.  That
            # multiply is NOT in the graph -- it happens on the Cortex-M55, by design (the
            # U55 MAC array only convolves against constant weights).  So DepGraph has no
            # edge between them and will happily prune cv4 to 24 and proto.cv3 to 16.
            # Nothing raises; the exported model is simply wrong.
            #
            # proto.semseg's last conv emits nc channels for the auxiliary semantic loss and
            # is pinned for the same reason a class head is: its width IS the class count.
            if isinstance(m, Segment):
                proto = getattr(m, "proto", None)
                pins = []
                if proto is not None:
                    if hasattr(proto, "cv3"):
                        pins.append(proto.cv3.conv)
                    if getattr(proto, "semseg", None) is not None:
                        pins.append(proto.semseg[-1])
                for pin in pins:
                    if pin not in ignored:
                        ignored.append(pin)
                        n_seg_pin += 1

        elif isinstance(m, PSABlock):
            ignored.append(m.attn)
            n_attn += 1
        elif isinstance(m, _ATTN_WHOLE):
            ignored.append(m)
            n_attn += 1

    assert n_detect == 1, f"expected exactly 1 Detect/Segment, found {n_detect}"
    assert n_attn > 0, "no attention module found -- C2PSA/PSABlock should exist in YOLO26"
    if head_mode == "intermediates":
        # 3 scales x (box, cls, coef) x (one2many, one2one) = 18, plus the two proto pins
        assert n_head_conv == 18, f"expected 18 head output convs, collected {n_head_conv}"
        assert n_seg_pin == 2, f"expected 2 segmentation pins, collected {n_seg_pin}"
    if head_mode.startswith("dw_free"):
        assert n_head_conv > 18, f"dw_free should ignore more than 18 convs, got {n_head_conv}"
    return ignored


def accumulate_detection_grads(model, data: str, imgsz: int, n_batches: int = 32,
                               batch: int = 16, device: str = "cuda:0", workers: int = 8):
    """Populate .grad on every parameter with the accumulated DETECTION loss gradient.

    GroupTaylorImportance scores a channel by |w * dL/dw| summed over its group, so unlike
    magnitude it needs a task and data.  Which task matters here: the whole reason to try
    Taylor is that magnitude scores a weight without knowing what it is FOR, and a detector's
    early high-resolution layers carry small-object evidence that is cheap in L2 norm.

    Isomorphic Pruning does the analogous thing on ImageNet with cross-entropy over 100
    batches of 64; we use the real v8DetectionLoss over n_batches x batch COCO images.

    Gradients are accumulated (never zeroed between batches) for a lower-variance estimate,
    exactly as in the original.
    """
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader, build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import DEFAULT_CFG

    cfg = get_cfg(DEFAULT_CFG, {"imgsz": imgsz, "task": "detect", "mode": "train",
                                "data": data, "batch": batch,
                                # augmentation off: the importance estimate should describe
                                # the model on the data it will be evaluated on, not on
                                # mosaics it never sees at deployment
                                "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0,
                                "scale": 0.0, "translate": 0.0, "fliplr": 0.0, "erasing": 0.0})
    info = check_det_dataset(data)
    ds = build_yolo_dataset(cfg, info["train"], batch, info, mode="val", rect=False, stride=32)
    dl = build_dataloader(ds, batch, workers, shuffle=True, rank=-1)

    # train() is required -- Detect.forward only returns the dict the loss needs in training
    # mode -- but it also puts BatchNorm into "use batch statistics AND update the running
    # ones", so merely measuring gradients would silently re-estimate every running_mean and
    # running_var on this calibration set.  Put the BN layers back into eval so the pass is
    # read-only.  (The TA/TB checkpoints in RESULTS.md were produced before this fix; see the
    # caveat there.)
    model = model.to(device).train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
    for prm in model.parameters():
        prm.requires_grad_(True)
        prm.grad = None
    model.args = cfg
    if hasattr(model, "criterion"):
        model.criterion = None          # rebuild against the current (already-pruned) head

    seen = 0
    for i, b in enumerate(dl):
        if i >= n_batches:
            break
        b["img"] = b["img"].to(device, non_blocking=True).float() / 255
        for k in ("cls", "bboxes", "batch_idx"):
            b[k] = b[k].to(device)
        loss, _ = model.loss(b)
        loss.sum().backward()
        seen += b["img"].shape[0]
    n_grad = sum(1 for prm in model.parameters() if prm.grad is not None)
    print(f"  taylor: accumulated grads over {seen} images, {n_grad}/{len(list(model.parameters()))} params have .grad")
    assert n_grad > 0, "no gradients were produced -- Taylor importance would be all zeros"
    return model.cpu().eval()


def build_pruner(
    model: nn.Module,
    example_inputs: torch.Tensor,
    ignored_layers: list[nn.Module],
    pruning_ratio: float,
    round_to: int = 8,
    importance: str = "magnitude",
) -> tp.pruner.GroupNormPruner:
    """Isomorphic + global group-L2 pruner.

    Both ``isomorphic`` and ``global_pruning`` must be True.  Scope assignment is an
    if/elif -- ``isomorphic`` short-circuits the ``global_pruning`` branch -- but channel
    *selection* still reads ``global_pruning``::

        if self.global_pruning:
            _pruning_indices = (imp <= thres).nonzero().view(-1)
        else:
            _pruning_indices = topk_indices

    and ``topk_indices`` was computed over the whole scope's concatenated importances, so
    indexing one group's channels with them would be misaligned.

    ``round_to=8`` keeps every surviving width a multiple of 8.

    ⚠️ 2026-10-08: the reason that used to be written here -- "Vela refuses odd channel counts,
    or drops to a slow non-INT8 path" -- was MEASURED AND IS FALSE.  Pruned at matched parameter
    count with round_to=1 (1.5408 M vs 1.5530 M), Vela compiles it happily: 793 NPU / 14 CPU
    operators, identical to round_to=8, no fallback and no refusal.  The real cost of unaligned
    widths is Flash, not operator placement: 1567.8 vs 1522.7 KiB, i.e. **+45 KiB despite 0.8%
    FEWER parameters**, because Vela's weight encoding is less efficient on unaligned widths.
    Latency is +0.70 ms (+1.7%).

    So we keep 8 for two reasons, neither of which is the Flash (519 KiB is left for firmware at
    the shipped ratio, so 45 KiB is affordable):

    1. It is the shipped, measured configuration.  The user's rule: **round_to=1 would have to be
       SIGNIFICANTLY BETTER to justify switching; a null keeps 8.**
    2. NOT portability.  I argued 8-alignment keeps the checkpoint efficient on NVIDIA edge parts;
       the user corrected it: NVIDIA's multiple-of-8 is the FP16 rule, and **the INT8 ideal is 16**.
       We deploy INT8, so 8, 24 and 40 are as misaligned for an INT8 Tensor Core as any other
       width.  round_to=8 buys nothing there.

    ⚠️ round_to=16, measured 2026-10-08, looks like a BETTER operating point and is unverified on
    accuracy.  rt=16 @0.30 against the shipped rt=8 @0.35: 1.8% MORE parameters, 13% faster
    (36.02 vs 41.42 ms), 38 KiB less SRAM, 21 KiB more Flash.  The two settings trace different
    trade-off curves -- rt=16 reaches a given SIZE from a shallower ratio, and at that size it
    carries 7.9% fewer MACs.  (The mechanism I first wrote here, that 16-alignment cuts hardest
    where the MACs are, is NOT established and the equal-ratio claim behind it was wrong: at a
    genuinely equal ratio of 0.35 the parameter counts are rt=1 1.6709 M, rt=8 1.5530 M, rt=16
    1.4254 M -- monotonically SMALLER with a bigger quantum, which is just rounding down.)
    Latency falls 13% on only 7.9% fewer MACs; the remainder is a 56% drop in flash access cycles,
    which alignment
    does explain and arithmetic does not.  Open risk, the user's: coarser granularity may crater
    accuracy (16-alignment deviates from the importance ranking by a median 17% against 8's 7%).
    See DECISIONS.md for the screening plan.
    Testing that properly costs three seeds on the rt=1 arm (~1.7 h on the single-class set at 0.53 h per run -- an earlier note said 24 h, which came from a figure that applies to COCO-seg, not the single-class set; the rt=8
    arm already has three), and nobody has a reason to expect a win, so it is not queued.
    Upstream Torch-Pruning does recommend "4x or 8x for acceleration", but its cited rationale is
    NVIDIA GPU tensor cores, which has nothing to do with this part.  16 would be pointless here:
    the 16-channel padding is Vela's SRAM feature-map storage quantum, and SRAM is not binding
    (615 of 1536 KiB).
    """
    if importance == "magnitude":
        imp = tp.importance.GroupMagnitudeImportance(p=2)
    elif importance == "taylor":
        # Requires .grad to be populated first -- see accumulate_detection_grads.
        imp = tp.importance.GroupTaylorImportance()
    elif importance == "lamp":
        # tp.importance.LAMPImportance(p=2) IS GroupMagnitudeImportance(normalizer="lamp"), so
        # this reuses the magnitude path and only swaps the normaliser.  LAMP divides out each
        # layer's own scale before ranking, so narrow early layers stop being systematically
        # ranked last -- on detection that keeps the stem at 16 where magnitude cut it to 3.
        imp = tp.importance.GroupMagnitudeImportance(p=2, normalizer="lamp")
    else:
        raise ValueError(
            f"importance must be 'magnitude', 'taylor' or 'lamp', got {importance!r}")

    return tp.pruner.GroupNormPruner(
        model,
        example_inputs,
        importance=imp,
        isomorphic=True,
        global_pruning=True,
        round_to=round_to,
        pruning_ratio=pruning_ratio,
        iterative_steps=1,          # outer python loop owns the iteration count
        ignored_layers=ignored_layers,
    )


def layer_widths(model: nn.Module) -> list[tuple[str, int, int]]:
    """(name, in_channels, out_channels) for every Conv2d -- for spotting pathologies
    such as the stem being pruned 16 -> 4, and for checking round_to actually applied."""
    return [
        (name, m.in_channels, m.out_channels)
        for name, m in model.named_modules()
        if isinstance(m, nn.Conv2d)
    ]
