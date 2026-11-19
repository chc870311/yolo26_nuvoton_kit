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
    """``GroupTaylorImportance`` with its BatchNorm term repaired, so BN gamma actually scores.

    THE BUG.  ``importance.py:508`` reads::

        # BN
        elif prune_fn == function.prune_groupnorm_out_channels:

    but a BatchNorm's ``prune_fn`` is ``function.prune_batchnorm_out_channels`` -- a different
    bound method (``BatchnormPruner.prune_out_channels`` vs ``GroupNormPruner.prune_out_channels``;
    both ``==`` and ``is`` are False).  So the branch never runs and BN gamma contributes nothing:
    the stock class computes "Taylor, conv term only", without any warning.

    HOW IT IS FIXED.  ``prune_groupnorm_out_channels`` has exactly ONE reader in the whole
    library -- that elif.  (The other two hits are its own definition and the ``__all__`` list;
    the dependency graph reaches the GroupNorm pruner through ``PrunerBox[ops.OPTYPE.GN]``, not
    through this name.)  So rebinding the module-level name around the scoring call moves the BN
    groups into the branch and touches nothing else.

    ⚠️ THE PRICE: while rebound, real GroupNorm layers would fall through and score nothing.
    That is sound only on a model without GroupNorm -- YOLO26n has 0 GroupNorm and 123
    BatchNorm2d.  ``build_pruner`` asserts the model has no GroupNorm before handing this back,
    so the trade cannot be made silently on a graph where it would be wrong.

    ⚠️ AND IT VERIFIES ITSELF, because this bug cannot be seen by reading: the comment says
    ``# BN`` and sits exactly where a BN branch belongs.  The only detection that works is
    counting how often the branch runs.  So every call also scores the group the unpatched way
    and counts how many groups actually CHANGED; ``scripts/prune.py`` asserts that count is
    non-zero afterwards.  If a future torch-pruning release fixes the typo (making the patch a
    no-op) or renames the symbol (making it ineffective), that assertion fires instead of
    silently producing an unfixed result under the "taylor_bnfix" name.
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

        # Same group, unpatched: read-only (it only touches .data and .grad), so scoring twice
        # is free of side effects.  Cheap enough -- this runs once per group, not per image.
        plain = super().__call__(group, **kwargs)
        self.n_groups += 1
        if fixed is not None and plain is not None and not torch.equal(fixed, plain):
            self.n_changed += 1
        return fixed


def force_quantum(model: nn.Module, example_inputs: torch.Tensor, round_to: int,
                  root_widths: dict[str, int], wanted_widths: dict[str, int],
                  ignored_layers: list[nn.Module],
                  verbose: bool = True) -> list[tuple[str, int, int]]:
    """Prune the groups the CLIFF dropped down to exactly ``round_to``.

    The cliff: Torch-Pruning rounds the number of channels a group should KEEP down to a
    multiple of ``round_to``; when that lands on 0 it asks to delete the whole layer, the
    over-prune check refuses, and the group is dropped -- leaving the layer at its ORIGINAL
    width with no log line.  A 16-channel conv therefore comes back at 16 under round_to=8,
    although 8 is a legal width.  Those 16 channels are an artefact of how the library gives
    up, not a consequence of the alignment constraint; this function removes that artefact.

    Only the CLIFF is removable.  ``model.2.m.0.cv1`` is 8 channels wide, so with the quantum at
    8 its only smaller legal width is 0: that layer is the FLOOR, it is arithmetic rather than an
    artefact, and it stays.  The condition below is therefore ``root > round_to``, not ``root >=``.

    Implemented through DepGraph directly rather than through ``pruning_ratio_dict`` on purpose:
    under ``isomorphic=True`` the per-scope target ratio is read from the first record in the
    scope, so a per-module ratio would either leak onto its scope-mates or be ignored, and which
    one it does is an internal detail.  Pruning the group explicitly is verifiable by printing
    the widths afterwards.

    ⚠️ ``wanted_widths`` IS REQUIRED AND THE FUNCTION IS WRONG WITHOUT IT.  "Still at its
    original width" alone only yields candidates with false positives: a layer the global
    threshold simply never touched looks identical, in the pruned model, to a layer the cliff
    dropped, and forcing such a layer (e.g. ``model.10.cv1`` from 128 channels to 8) produces a
    model that cannot run a forward pass at all.  The pruned model alone cannot tell the two
    apart; the round_to=1 reference widths can:

        cliff  ==  (pruned width == original width)          # nothing was removed
                   and (original width > round_to)           # a smaller legal width exists
                   and (wanted width < round_to)             # and the ranking wanted fewer than
                                                             # the quantum, i.e. it rounded to 0

    The third clause is what rejects an untouched wide layer: if round_to=1 wants e.g. 31 of 32
    channels, that is nowhere near the quantum, so the layer is untouched rather than skipped.
    A real cliff looks like round_to=1 wanting e.g. 3 or 6 channels of a 16-wide conv -- below
    the quantum of 8.

    Returns the list of ``(name, from, to)`` actually changed, so the caller can assert on it.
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
            # the cliff signature -- all three clauses, see the docstring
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
        # A forward pass costs a second and turns a broken prune (e.g. one that cut into an
        # attention group) into a loud error instead of a checkpoint that cannot run.
        with torch.no_grad():
            model(example_inputs)
    return changed


def build_ignored_layers(model: nn.Module, head_mode: str = "dw_free",
                         protect_front: int = 0) -> list[nn.Module]:
    """Collect the modules Torch-Pruning must not use as pruning-group roots.

    ``head_mode`` (effects described for yolo26n @320 at a 30% channel ratio):

    * ``"frozen"`` -- ignore the whole Detect.  Looks like the safe choice but has a
      side effect: ``cv3[i][0][0]`` is a **DWConv**, and a depthwise conv ties its input
      channels to its output channels, so it lands on the *out-channel* side of the
      group rooted at the neck output.  TP's ``get_all_groups`` drops an entire group if
      any out-channel member is ignored -- so freezing the whole head also freezes
      layers 16/19/22, i.e. the P3/P4/P5 neck outputs (64/128/256 channels): those three
      stay at their original widths.

    * ``"dw_free"`` -- ignore every conv in the head EXCEPT the depthwise ones.  All head
      intermediate widths (c2=16, c3=80) are preserved, while the DWConvs are free to
      follow the neck, so layers 16/19/22 stay prunable.  Best of both.

    * ``"intermediates"`` -- ignore only the final 1x1 conv of each branch, as
      xuexiren/yolo-prune does.  Consequence at 30%: every scale's box tower first conv
      drops 16 -> 8, and P4's classification tower narrows to 40 channels feeding an
      80-class output.  Not recommended.

    Why PSABlock.attn is ALWAYS ignored, in every mode:
    ``Attention`` freezes ``num_heads`` / ``key_dim`` / ``head_dim`` as plain Python ints
    at construction and then does
    ``qkv.view(B, num_heads, key_dim*2 + head_dim, N)`` in forward.  Torch-Pruning
    reshapes the qkv conv weight but has no way to know those three ints must change with
    it, so any pruning there produces a shape error -- and ``self.scale = key_dim**-0.5``
    would be wrong even if you fixed the view by hand.  YOLOv8 never hit this because it
    has no attention at all; C2PSA/PSABlock arrived with YOLO11.

    ``protect_front=K`` additionally ignores every Conv2d in the first K backbone blocks,
    i.e. ``model.model[0] .. model.model[K-1]``, so those narrow, high-resolution layers keep
    their original widths (e.g. the stem stays ``3 -> 16`` instead of being cut to ``3 -> 3``).
    A ``round_to`` floor only holds a layer whose original width already equals the quantum;
    a wider front layer such as ``model.1`` (32 channels) is still pruned unless protected.

    Note on semantics: TP's ``get_all_groups`` drops an ENTIRE group if any member is in
    ``ignored_layers`` *on its out-channel side*.  Ignoring the whole Detect is still safe
    because the head's first convs consume neck outputs as *in*-channel dependencies,
    which do not trigger that rule -- so the neck still gets pruned and the head's input
    widths simply follow.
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
                # Every conv in the head except the depthwise ones, which must stay free
                # to follow the neck (see the docstring).  A DWConv wraps exactly one
                # nn.Conv2d, so excluding by identity is enough.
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
    """Populate .grad on every parameter with the accumulated DETECTION loss gradient.

    GroupTaylorImportance scores a channel by |w * dL/dw| summed over its group, so unlike
    magnitude it needs a task and data: magnitude scores a weight without knowing what it is
    FOR, Taylor asks how much the detection loss would move.

    ⚠️ Stock GroupTaylorImportance's BatchNorm branch compares the wrong function object, so
    BN gamma contributes nothing to the score ("Taylor, conv term only").  Use
    ``importance="taylor_bnfix"`` (``BNFixedGroupTaylor``) for the full criterion.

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
    # read-only.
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

    ``round_to`` keeps every surviving width a multiple of ``round_to``.  It is not needed for
    Vela compatibility: Vela places aligned and unaligned models identically (no operator
    refused, none moved to the CPU); unaligned widths only cost some Flash through less
    efficient weight encoding.

    ⚠️ With ``round_to > 1``, a group whose kept width rounds down to 0 is silently left at its
    ORIGINAL width (the "cliff", see ``force_quantum``).  If you want a narrow layer such as
    the stem kept at full width, protect it explicitly with ``protect_front`` instead of
    relying on that rounding behaviour.
    """
    if importance == "magnitude":
        imp = tp.importance.GroupMagnitudeImportance(p=2)
    elif importance == "taylor":
        # Requires .grad to be populated first -- see accumulate_detection_grads.
        # ⚠️ This class's BatchNorm branch compares the wrong function object, so BN gamma
        # contributes nothing ("Taylor, conv term only").  Left unpatched on purpose; use
        # 'taylor_bnfix' for the corrected criterion.
        imp = tp.importance.GroupTaylorImportance()
    elif importance == "taylor_bnfix":
        # BN term repaired -- see BNFixedGroupTaylor's docstring.
        gn = [n for n, m in model.named_modules() if isinstance(m, nn.GroupNorm)]
        assert not gn, (
            "BNFixedGroupTaylor rebinds prune_groupnorm_out_channels, which would leave these "
            f"GroupNorm layers unscored: {gn}.  Fix the library instead."
        )
        imp = BNFixedGroupTaylor()
    elif importance == "activation":
        # ActivationImportance hooks every conv and scores its INPUT channels by
        # ``input.abs().mean((0, 2, 3))`` -- a per-channel E[|x|] collected over whatever data
        # you push through.  No weights, no gradients: it asks "how big is the signal this
        # channel actually carries", not "how big are its weights" (magnitude) or "how much
        # would the loss move" (Taylor).  The idea mirrors activation-aware LLM quantisation:
        # a small weight is not safe to drop if the activation multiplying it is large.
        #
        # ⚠️ Needs a forward pass over calibration data (hence --calib-*), but NO backward
        # pass, so it is cheaper than the Taylor criteria.
        imp = tp.importance.ActivationImportance()
    elif importance == "lamp":
        # LAMP (Lee et al., ICLR 2021, arXiv 2010.07611) scores a weight by
        # w^2 / sum_{v >= u} w^2 within its own layer, which guarantees at least one survivor
        # per layer -- aimed at "a global threshold treats small layers unfairly".  Caveats:
        #   * the original paper is UNSTRUCTURED.  Torch-Pruning keeps the two-level shape
        #     and swaps layer->dependency group and connection->channel, so this is an
        #     adaptation of the method to structured pruning.
        #   * in Torch-Pruning LAMP is a NORMALIZER, not a separate score, so this is
        #     group-L2 magnitude with lamp normalisation rather than a different measurement.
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
