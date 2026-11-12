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
    """``GroupTaylorImportance`` with pitfall 27 repaired, so BatchNorm gamma actually scores.

    THE BUG.  ``importance.py:508`` reads::

        # BN
        elif prune_fn == function.prune_groupnorm_out_channels:

    but a BatchNorm's ``prune_fn`` is ``function.prune_batchnorm_out_channels`` -- a different
    bound method (``BatchnormPruner.prune_out_channels`` vs ``GroupNormPruner.prune_out_channels``;
    both ``==`` and ``is`` are False).  So the branch never runs and BN gamma contributes nothing.
    Every Taylor arm in this repo before 2026-10-15 is therefore "Taylor, conv term only".

    WHY THIS CLASS EXISTS AT ALL, given that the comparison in RESULTS.md 7c ("iterative loses,
    and it is not the criterion") is immune -- both sides ran the same buggy code, so the bug
    cancels.  The reason is the PAPER, not the comparison: we cite Isomorphic Pruning (ECCV'24),
    and that method uses gradient-based Taylor importance.  With the bug we have no data point
    that correctly implements the method we cite.  Renaming the arm fixes "did we misdescribe
    what we did"; it cannot fix "did we ever implement it".

    HOW IT IS FIXED.  ``prune_groupnorm_out_channels`` has exactly ONE reader in the whole
    library -- that elif.  (The other two hits are its own definition and the ``__all__`` list;
    the dependency graph reaches the GroupNorm pruner through ``PrunerBox[ops.OPTYPE.GN]``, not
    through this name.)  So rebinding the module-level name around the scoring call moves the BN
    groups into the branch and touches nothing else.

    ⚠️ THE PRICE: while rebound, real GroupNorm layers would fall through and score nothing.
    That is sound here and ONLY here -- YOLO26n has 0 GroupNorm and 123 BatchNorm2d (measured).
    ``build_pruner`` asserts the model has no GroupNorm before handing this back, so the trade
    cannot be made silently on a graph where it would be wrong.

    ⚠️ AND IT VERIFIES ITSELF, because pitfall 27's whole lesson is that you cannot see this by
    reading: the comment says ``# BN`` and sits exactly where a BN branch belongs.  The only
    detection that works is counting how often the branch runs.  So every call also scores the
    group the unpatched way and counts how many groups actually CHANGED; ``scripts/prune.py``
    asserts that count is non-zero afterwards.  If a future torch-pruning release fixes the
    typo (making the patch a no-op) or renames the symbol (making it ineffective), that
    assertion fires instead of us shipping a silently-unfixed arm under a "fixed" name.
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

    WHY THIS EXISTS (2026-10-10, the user's objection).  Torch-Pruning rounds the number of
    channels a group should KEEP down to a multiple of ``round_to``; when that lands on 0 it asks
    to delete the whole layer, the over-prune check refuses, and the group is dropped -- leaving
    the layer at its ORIGINAL width with no log line (pitfall 20).  A 16-channel conv therefore
    comes back at 16 when the only thing alignment actually forbids is widths that are not
    multiples of 8: **8 was legal all along**.  So that layer's 16 channels are an artefact of
    how the library gives up, not a consequence of the alignment constraint.

    That artefact is inside our headline result.  At the deployment rung the round_to=8 arm has
    three originally-16-channel front convs parked at 16 while the matched round_to=1 arm cuts
    them, which is 24 channels the aligned arm keeps for free -- so the measured -0.0282 INT8 mAP
    changes TWO things at once and is not a measurement of alignment.  Running the aligned arm
    with those groups forced to 8 instead is the only comparison in this project that isolates
    alignment itself.

    Only the CLIFF is removable.  ``model.2.m.0.cv1`` is 8 channels wide, so with the quantum at
    8 its only smaller legal width is 0: that layer is the FLOOR, it is arithmetic rather than an
    artefact, and it stays.  The condition below is therefore ``root > round_to``, not ``root >=``.

    Implemented through DepGraph directly rather than through ``pruning_ratio_dict`` on purpose:
    under ``isomorphic=True`` the per-scope target ratio is read from the first record in the
    scope, so a per-module ratio would either leak onto its scope-mates or be ignored, and which
    one it does is an internal detail.  Pruning the group explicitly is verifiable by printing
    the widths afterwards, which is the only check pitfall 20 accepts.

    ⚠️ ``wanted_widths`` IS REQUIRED AND THE FUNCTION IS WRONG WITHOUT IT.  The first version of
    this function identified a cliff as "still at its original width", which is pitfall 20's step
    ONE -- a candidate list with false positives -- and the test run immediately proved why that
    is not enough: it took ``model.10.cv1`` from 128 channels to 8, because a layer the global
    threshold simply never touched looks identical, in the pruned model, to a layer the cliff
    dropped.  It then produced a model that could not run a forward pass at all.  You cannot tell
    the two apart from the pruned model alone; that is exactly what pitfall 20 says, and the
    round_to=1 reference widths are the discriminator it prescribes:

        cliff  ==  (pruned width == original width)          # nothing was removed
                   and (original width > round_to)           # a smaller legal width exists
                   and (wanted width < round_to)             # and the ranking wanted fewer than
                                                             # the quantum, i.e. it rounded to 0

    The third clause is what rejects an untouched wide layer: at the shallow rungs round_to=1
    wants 31 of 32 channels in ``model.13.m.0.cv2``, which is nowhere near the quantum, so that
    layer is untouched rather than skipped.  At the deployment rung round_to=1 wants 3, 6 and 6
    channels in the three 16-wide front convs -- all below 8 -- which is the real signature.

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
        # The first version of this function produced a checkpoint that could not run at all
        # (it had pruned into an attention group).  A forward pass costs a second and makes that
        # class of mistake loud instead of silent.
        with torch.no_grad():
            model(example_inputs)
    return changed


def build_ignored_layers(model: nn.Module, head_mode: str = "dw_free",
                         protect_front: int = 0) -> list[nn.Module]:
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

    ``protect_front=K`` additionally ignores every Conv2d in the first K backbone blocks,
    i.e. ``model.model[0] .. model.model[K-1]``.  It began as the intervention test of why
    round_to=8 beats round_to=1 -- the alignment story said round_to=8 wins because rounding
    accidentally holds the narrow front layers at full width (the stem goes ``3 -> 16``
    instead of ``3 -> 3``), so round_to=1 WITH the front protected should recover the gap.

    ⚠️ IT IS NO LONGER "for ONE experiment, do not use in production".  24 runs (8 arms x 3
    seeds) later, protecting the front is the ONLY factor that moved, and the alignment it was
    built to test does nothing:

      front protection          +0.0245   6.6 se   <- and with 4.3% FEWER parameters
      alignment on/off          -0.0031   0.4 se
      quantum 8 vs 16           -0.0004   0.2 se   <- matched on BOTH params and MACs
      quantum 1 vs 8, front protected
                                -0.0038   1.9 se   <- the aligned arm had MORE MACs here

    ⭐ And the accidental protection is INCOMPLETE, which is the one genuinely new thing the
    last pair bought.  At quantum 16 the floor freezes every layer whose root width IS 16,
    but ``model.1`` has a root width of 32 and 16 is a legal multiple, so it still gets
    pruned in half.  Explicit protection keeps it at 32 -- front sum 104 vs 88 -- and that is
    worth a further +0.0072 (3.3 se on the n=3 sd, 2.5 se on the estimator).  So "alignment
    protects the narrow front for free" is half true: it protects the layers that are already
    AT the quantum, and misses the ones merely near it.

    Production guidance: turn it on.  The cost is +0.4% parameters and +4.7% MACs at K=2, and
    the deployment-rung measurement is in RESULTS.md 7u/7w.

    Why PSABlock.attn is ALWAYS ignored:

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
    magnitude it needs a task and data.  Which task matters here: the whole reason to try
    Taylor is that magnitude scores a weight without knowing what it is FOR, and a detector's
    early high-resolution layers were SUPPOSED to carry small-object evidence that is cheap in
    L2 norm.
    ⚠️ That motivation was tested and did not survive (2026-10-10).  The AP_small fingerprint it
    predicts died to a null test: the control arm's own data orders produce the same small-bucket
    excess (5.0-14.0 pp against the real comparison's 8.5-11.5) and the same small > medium >
    large ordering, so the statistic has no discriminating power -- see pitfall 26.  Keep the
    sentence above as the historical reason this code exists, not as a finding.

    ⚠️⚠️ And every Taylor number this function has ever produced carries pitfall 27:
    GroupTaylorImportance's BatchNorm branch compares the wrong function object, so BN gamma
    contributes nothing to the score.  This arm is "Taylor with the conv term only".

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

    ⚠️ The reason given here until 2026-10-08 was WRONG and had never been measured: it claimed
    Vela refuses odd channel counts, zero-pads them into misaligned concat/split indices, or
    drops to a slow non-INT8 path.  Measured on Ethos-U55-256 at matched parameters (1.4069 M
    aligned against 1.4025 M unaligned, both pruned from the official checkpoint, neither
    fine-tuned, same calibration set and Vela flags):

        round_to    NPU ops   CPU ops   Flash KiB   SRAM KiB   MACs
             8        772        14      1470.69     584.06    343.5 M
             1        772        14      1502.66     571.56    319.9 M

    Identical placement -- no refusal, no fallback, not one operator moved to the CPU.  The
    hair-seg line measured the same thing independently (793/14 both ways).  Cost of dropping
    alignment is +32 KiB Flash from less efficient weight encoding; SRAM moved -12.5 KiB, which
    is inside the 44.8 KiB floor below which we cannot attribute an arena difference to
    architecture, so it means nothing.  Latency is not comparable here because matching
    parameters left the unaligned model with 6.9% fewer MACs.

    The real reason to keep 8 is accuracy, not toolchain compatibility -- and as of 2026-10-10
    that is where the measured part stops.  What is measured, 3 data orders per arm at matched
    parameters (1.4069 M aligned vs 1.4025 M unaligned, same recipe, same activation):

        FP32   -0.02523  (11.87 sigma)
        INT8   -0.02822  ( 7.72 sigma)
        gap    +0.00299  ( 0.86 sigma -- below our readability threshold, so NOT a finding)

    ⚠️⚠️ UPDATED 2026-10-12, AND THE ATTRIBUTION CHANGED.  Four arms at three seeds each, all
    matched on parameters at the deployment size, say the 0.028 is NOT a property of alignment:

        arm                       stem   INT8     sd      0.2 gate
        round_to=1                   3   0.1782   0.0055  fail
        round_to=8, cliff removed    8   0.1751   0.0108  fail
        round_to=8                  16   0.2064   0.0031  pass
        round_to=16                 16   0.2054   0.0034  pass

        within-group  stem 3 vs 8       -0.0031   0.4 se   not readable
        within-group  quantum 8 vs 16   -0.0010   0.4 se   not readable
        between-group stem 8 vs 16      +0.0313   4.8 se   readable

    So whether the model is aligned at all (quantum 1 against 8), how large the quantum is (8
    against 16), and the 24 channels the cliff leaves behind are ALL inside 0.4 se.  What carries
    the effect is whether the first conv keeps its original 16 channels, and cutting it to 8 is as
    bad as cutting it to 3.  The deployment gate splits on the same line.

    The practical consequence for this function: keep round_to=8 for the arena bricks (pitfall
    18), but do not expect the quantum itself to buy accuracy.  A 16-channel stem has two
    legitimate sources -- quantum 16, measured equal to quantum 8 here, or explicit front
    protection via protect_front.  Relying on round_to=8 plus the cliff is relying on a library
    bug for 0.031 of INT8 mAP.

    ⚠️ One confound remains: the stem-16 group carries 5.9% more MACs, worth up to a third of the
    effect by the (unreliable) slope we have.  The protect_front arms separate it; see
    DECISIONS.md.  The older story -- "alignment buys a floor under the narrow early layers" -- is
    dead: the cliff-removed arm has a floor under every layer and scores with the unaligned one.

    Alignment does not buy Vela compatibility, which was never at risk.
    """
    if importance == "magnitude":
        imp = tp.importance.GroupMagnitudeImportance(p=2)
    elif importance == "taylor":
        # Requires .grad to be populated first -- see accumulate_detection_grads.
        # ⚠️ Pitfall 27: this class's BatchNorm branch compares the wrong function object, so
        # BN gamma contributes nothing.  Results from it are "Taylor, conv term only".
        # KEPT AS-IS DELIBERATELY so the 24 existing Taylor runs stay reproducible; use
        # 'taylor_bnfix' for the corrected criterion.
        imp = tp.importance.GroupTaylorImportance()
    elif importance == "taylor_bnfix":
        # Pitfall 27 repaired -- see BNFixedGroupTaylor's docstring for why the paper needs it.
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
        # would the loss move" (Taylor).
        #
        # WHY THIS ARM EXISTS (the user's question, 2026-11-05).  LLM quantisation hit the same
        # wall and answered it this way: a small weight is not safe to drop if the activation
        # multiplying it is large, which is why those methods calibrate on activations rather
        # than ranking weights.  Our stem is the textbook case of that -- the smallest weights
        # in the network sitting on the largest feature map (160x160) -- and we have been
        # patching it by hand with --protect-front, a rule written in terms of POSITION.
        # If E[|x|] alone keeps the stem, the right explanation is "the front matters because
        # its activations are large", which generalises to other architectures; if it does not,
        # then LAMP's advantage is the within-layer renormalisation itself and position is a
        # coincidence.  Both answers are worth having and neither costs a gradient.
        #
        # ⚠️ Needs a forward pass over calibration data (hence --calib-*), but NO backward, so
        # it is about half the cost of the Taylor arms and runs on CPU in minutes.
        imp = tp.importance.ActivationImportance()
    elif importance == "lamp":
        # LAMP (Lee et al., ICLR 2021, arXiv 2010.07611) scores a weight by
        # w^2 / sum_{v >= u} w^2 within its own layer, which guarantees at least one survivor
        # per layer -- aimed squarely at "a global threshold treats small layers unfairly",
        # which is the disease we measured on the stem.  Two caveats to carry into the writeup:
        #   * the original paper is UNSTRUCTURED ("we focus on the unstructured sparsity";
        #     `filter` and `channel` appear 0 times).  Torch-Pruning keeps the two-level shape
        #     and swaps layer->dependency group and connection->channel.  So this arm is an
        #     adaptation, and the paper cannot be cited as having done structured pruning.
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
