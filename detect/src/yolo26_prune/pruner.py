"""Torch-Pruning setup for YOLO26."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch_pruning as tp
from ultralytics.nn.modules import Detect, DWConv
from ultralytics.nn.modules.block import PSA, PSABlock

try:                                    # AAttn only exists in some versions
    from ultralytics.nn.modules.block import AAttn
    _ATTN_WHOLE = (PSA, AAttn)
except ImportError:                     # pragma: no cover
    _ATTN_WHOLE = (PSA,)

__all__ = ["build_ignored_layers", "build_pruner", "layer_widths", "force_quantum",
           "BNFixedGroupTaylor"]


class BNFixedGroupTaylor(tp.importance.GroupTaylorImportance):
    """``GroupTaylorImportance`` with the BatchNorm gamma term included in the score.

    Torch-Pruning's BatchNorm branch checks against the GroupNorm prune function, so it
    never runs for BatchNorm layers. This class temporarily rebinds that name during
    scoring (valid only for models without GroupNorm, which ``build_pruner`` checks).

    Each group is also scored without the fix; ``n_changed`` counts the groups whose score
    differs, so the caller can check that the fix had an effect.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_groups = 0
        self.n_changed = 0

    def __call__(self, group, **kwargs):
        from torch_pruning.pruner import function as _f

        original = _f.prune_groupnorm_out_channels
        _f.prune_groupnorm_out_channels = _f.prune_batchnorm_out_channels
        try:
            fixed = super().__call__(group, **kwargs)
        finally:
            _f.prune_groupnorm_out_channels = original

        # Score again without the fix (read-only) to count changed groups.
        plain = super().__call__(group, **kwargs)
        self.n_groups += 1
        if fixed is not None and plain is not None and not torch.equal(fixed, plain):
            self.n_changed += 1
        return fixed


def force_quantum(model: nn.Module, example_inputs: torch.Tensor, round_to: int,
                  root_widths: dict[str, int], wanted_widths: dict[str, int],
                  ignored_layers: list[nn.Module],
                  verbose: bool = True) -> list[tuple[str, int, int]]:
    """Prune to exactly ``round_to`` channels each group that pruning left at full width
    because its kept width rounded down to 0.

    A conv is selected when all of these hold:

        pruned width == original width
        and original width > round_to
        and wanted width < round_to     (from ``wanted_widths``, a round_to=1 prune)

    ``wanted_widths`` is required: without it, layers the pruner simply did not touch
    could not be told apart from layers it skipped.

    Returns the list of ``(name, from, to)`` changed.
    """
    imp_fn = tp.importance.GroupMagnitudeImportance(p=2)
    ignored_ids = set()
    for m in ignored_layers:
        for sub in m.modules():
            ignored_ids.add(id(sub))

    changed: list[tuple[str, int, int]] = []
    while True:                      # rebuild the graph after each prune: indices shift
        DG = tp.DependencyGraph().build_dependency(model, example_inputs=example_inputs)
        target = None
        for name, mod in model.named_modules():
            if not isinstance(mod, nn.Conv2d) or id(mod) in ignored_ids:
                continue
            root = root_widths.get(name, 0)
            want = wanted_widths.get(name, root)
            # selection rule, see the docstring
            if (mod.out_channels == root and root > round_to and root % round_to == 0
                    and want < round_to):
                if any(c[0] == name for c in changed):
                    continue
                target = (name, mod, root)
                break
        if target is None:
            break
        name, mod, root = target
        group = DG.get_pruning_group(mod, tp.prune_conv_out_channels,
                                     list(range(mod.out_channels)))
        order = imp_fn(group).argsort()                  # ascending: least important first
        idxs = sorted(int(i) for i in order[: root - round_to])
        group = DG.get_pruning_group(mod, tp.prune_conv_out_channels, idxs)
        assert DG.check_pruning_group(group), (
            f"force_quantum: pruning {name} from {root} to {round_to} was refused by DepGraph")
        group.prune()
        assert mod.out_channels == round_to, (
            f"force_quantum: {name} should be {round_to} after pruning, got {mod.out_channels}")
        changed.append((name, root, round_to))
        if verbose:
            print(f"  force_quantum: {name} {root} -> {round_to} "
                  f"(held at root width by the cliff; rt=1 wanted {wanted_widths.get(name)})")
    if verbose and not changed:
        print("  force_quantum: no cliff-skipped group found -- nothing to force")
    if changed:
        # Run a forward pass to fail early on a broken prune.
        with torch.no_grad():
            model(example_inputs)
    return changed


def build_ignored_layers(model: nn.Module, head_mode: str = "dw_free",
                         protect_front: int = 0) -> list[nn.Module]:
    """Collect the modules Torch-Pruning must not prune.

    ``head_mode``:

    * ``"frozen"`` -- ignore the whole Detect head. Because the head's depthwise convs are
      tied to the neck outputs, the P3/P4/P5 neck outputs also keep their widths.
    * ``"dw_free"`` -- ignore every head conv except the depthwise ones, so head widths are
      kept while the neck outputs can still be pruned.
    * ``"intermediates"`` -- ignore only the final conv of each head branch.

    Attention modules are always ignored: their head sizes are fixed integers, so pruning
    their convs would break the reshape in forward.

    ``protect_front=K`` also ignores every Conv2d in the first K backbone blocks.
    """
    valid = {"frozen", "dw_free", "intermediates"}
    if head_mode not in valid:
        raise ValueError(f"head_mode must be one of {sorted(valid)}, got {head_mode!r}")

    ignored: list[nn.Module] = []
    n_detect = n_head_conv = n_attn = 0

    for m in model.modules():
        if isinstance(m, Detect):
            n_detect += 1
            if head_mode == "frozen":
                ignored.append(m)
            elif head_mode == "dw_free":
                # Every head conv except the depthwise ones (see the docstring).
                dw_ids = {id(dw.conv) for dw in m.modules() if isinstance(dw, DWConv)}
                for sub in m.modules():
                    if isinstance(sub, nn.Conv2d) and id(sub) not in dw_ids:
                        ignored.append(sub)
                        n_head_conv += 1
            else:
                for attr in ("cv2", "cv3", "one2one_cv2", "one2one_cv3"):
                    branch = getattr(m, attr, None)
                    if branch is None:
                        continue
                    for block in branch:
                        # cv3 is a nested Sequential; [-1] is the final Conv2d either way
                        ignored.append(block[-1] if isinstance(block, nn.Sequential) else block)
                        n_head_conv += 1
        elif isinstance(m, PSABlock):
            ignored.append(m.attn)
            n_attn += 1
        elif isinstance(m, _ATTN_WHOLE):
            ignored.append(m)
            n_attn += 1

    assert n_detect == 1, f"expected exactly 1 Detect, found {n_detect}"
    assert n_attn > 0, "no attention module found -- C2PSA/PSABlock should exist in YOLO26"
    if head_mode == "intermediates":
        assert n_head_conv == 12, f"expected 12 head output convs, collected {n_head_conv}"
    if head_mode == "dw_free":
        assert n_head_conv > 12, f"dw_free should ignore more than 12 convs, got {n_head_conv}"

    if protect_front:
        assert protect_front <= len(model.model) - 1, (
            f"protect_front={protect_front} but the model has {len(model.model)} blocks")
        n_front = 0
        for i in range(protect_front):
            for sub in model.model[i].modules():
                if isinstance(sub, nn.Conv2d):
                    ignored.append(sub)
                    n_front += 1
        assert n_front > 0, (
            f"protect_front={protect_front} matched no Conv2d -- the backbone layout changed")
        print(f"  protect_front={protect_front}: ignoring {n_front} conv(s) in "
              f"model.0..model.{protect_front - 1}")
    return ignored



def accumulate_detection_grads(model, data: str, imgsz: int, n_batches: int = 32,
                               batch: int = 16, device: str = "cuda:0", workers: int = 8):
    """Fill ``.grad`` on every parameter with the detection-loss gradient accumulated over
    ``n_batches`` batches, for Taylor importance. Returns the model on CPU in eval mode.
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

    # train() is needed for the loss outputs; BatchNorm stays in eval so its running
    # statistics are not updated.
    model = model.to(device).train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
    for prm in model.parameters():
        prm.requires_grad_(True)
        prm.grad = None
    model.args = cfg
    if hasattr(model, "criterion"):
        model.criterion = None          # rebuild for the current head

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
    """Build an isomorphic, global group pruner with the chosen importance criterion.

    ``isomorphic`` and ``global_pruning`` must both be True; with isomorphic alone the
    channel selection is misaligned. ``round_to`` keeps every pruned width a multiple of
    ``round_to``; a group whose kept width rounds to 0 is left unpruned (see
    ``force_quantum``).
    """
    if importance == "magnitude":
        imp = tp.importance.GroupMagnitudeImportance(p=2)
    elif importance == "taylor":
        # Requires .grad (see accumulate_detection_grads). Omits the BatchNorm term;
        # use 'taylor_bnfix' to include it.
        imp = tp.importance.GroupTaylorImportance()
    elif importance == "taylor_bnfix":
        # See BNFixedGroupTaylor.
        gn = [n for n, m in model.named_modules() if isinstance(m, nn.GroupNorm)]
        assert not gn, (
            "BNFixedGroupTaylor rebinds prune_groupnorm_out_channels, which would leave these "
            f"GroupNorm layers unscored: {gn}.  Fix the library instead."
        )
        imp = BNFixedGroupTaylor()
    elif importance == "activation":
        # Scores channels by mean |activation| on calibration data (forward passes only).
        imp = tp.importance.ActivationImportance()
    elif importance == "lamp":
        # Group-L2 magnitude with LAMP normalization within each group.
        imp = tp.importance.LAMPImportance(p=2)
    else:
        raise ValueError(
            "importance must be 'magnitude', 'taylor', 'taylor_bnfix' or 'lamp', "
            f"got {importance!r}")

    return tp.pruner.GroupNormPruner(
        model,
        example_inputs,
        importance=imp,
        isomorphic=True,
        global_pruning=True,
        round_to=round_to,
        pruning_ratio=pruning_ratio,
        iterative_steps=1,
        ignored_layers=ignored_layers,
    )


def layer_widths(model: nn.Module) -> list[tuple[str, int, int]]:
    """(name, in_channels, out_channels) for every Conv2d."""
    return [
        (name, m.in_channels, m.out_channels)
        for name, m in model.named_modules()
        if isinstance(m, nn.Conv2d)
    ]
