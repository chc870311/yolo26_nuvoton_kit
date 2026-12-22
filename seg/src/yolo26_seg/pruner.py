"""Torch-Pruning setup for YOLO26-seg: ignored layers, importance and the pruner itself."""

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

    ``head_mode``:

    * ``"frozen"`` -- ignore the whole head.  Because the head's depthwise convs are tied
      to the neck outputs, this also keeps the P3/P4/P5 neck outputs at full width.

    * ``"dw_free"`` -- ignore every head conv except the depthwise ones, so head widths are
      kept while the neck outputs stay prunable.

    * ``"dw_free_strict"`` -- dw_free, and also keep ``proto.upsample`` (ConvTranspose2d).

    * ``"dw_free_proto"`` -- dw_free, but the prototype branch is prunable, except
      ``proto.cv3`` and the training-only ``semseg``.  Default in prune.py.

    * ``"intermediates"`` -- ignore only the final conv of each head branch, so the head's
      internal convs are pruned too.

    In every mode the attention blocks are ignored: ``Attention`` stores its head sizes as
    plain ints, so pruning its channels would break its reshape.
    """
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
                # ConvTranspose2d is not a Conv2d subclass, so proto.upsample stays prunable
                # unless dw_free_strict is chosen.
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

            # Segmentation pins, applied in every mode.  The mask is sigmoid(coef @ proto),
            # computed outside the graph, so the pruner cannot see that proto.cv3's width must
            # match the nm coefficients.  semseg[-1] outputs nc channels.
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
    """Populate .grad on every parameter with the detection loss gradient, for Taylor importance.

    Gradients are accumulated over ``n_batches`` batches of ``data`` without zeroing.
    """
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader, build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import DEFAULT_CFG

    cfg = get_cfg(DEFAULT_CFG, {"imgsz": imgsz, "task": "detect", "mode": "train",
                                "data": data, "batch": batch,
                                # augmentation off
                                "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0,
                                "scale": 0.0, "translate": 0.0, "fliplr": 0.0, "erasing": 0.0})
    info = check_det_dataset(data)
    ds = build_yolo_dataset(cfg, info["train"], batch, info, mode="val", rect=False, stride=32)
    dl = build_dataloader(ds, batch, workers, shuffle=True, rank=-1)

    # Training mode is needed for the loss, but BatchNorm is kept in eval so its running
    # statistics are not changed.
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

    ``isomorphic`` and ``global_pruning`` must both be True for channel selection to line
    up with the scope's importances.

    ``round_to`` keeps every surviving width a multiple of that value.
    """
    if importance == "magnitude":
        imp = tp.importance.GroupMagnitudeImportance(p=2)
    elif importance == "taylor":
        # Requires .grad to be populated first -- see accumulate_detection_grads.
        imp = tp.importance.GroupTaylorImportance()
    elif importance == "lamp":
        # Magnitude normalised per layer, so narrow layers are not always ranked last.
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
    """(name, in_channels, out_channels) for every Conv2d."""
    return [
        (name, m.in_channels, m.out_channels)
        for name, m in model.named_modules()
        if isinstance(m, nn.Conv2d)
    ]
