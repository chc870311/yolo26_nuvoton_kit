"""Identify a segmentation model's output tensors by SIGNATURE POSITION, never by shape.

WHY THIS FILE EXISTS.  Two earlier attempts in this project got it wrong in two different ways,
and both failures are silent on the model they were written for:

  1. Sorting by the in-graph tensor id.  ``get_output_details()`` entries carry an ``index``
     field; it is the tensor's id inside the graph, NOT its position in the output signature.
     Sorting by it produced a manifest whose names, shapes and quantisation parameters were each
     individually right while the PAIRING of meaning to tensor was wrong.  A board hardcoding
     that table would dequantise box_P4 with cls_P3's scale and emit wrong boxes with no error.

  2. Grouping by shape.  Pick the tensor whose last dimension is ``nm`` as the coefficients, the
     one that is ``nc`` as the classes, the rest as boxes.  This works for nc=80 and fails by
     construction elsewhere: with ``reg_max=1`` a box tensor is (1, HW, 4), so at **nc=4** boxes
     and classes are indistinguishable, and at **nc=32** classes collide with the mask
     coefficients.  Both cases arise the moment someone trains on their own dataset.

POSITION IS THE ONLY THING THAT SURVIVES.  The exporter emits a fixed order and that order is
part of the model's interface:

    0,1,2  box_P3..P5   (1, HW, 4*reg_max)   raw ltrb in stride units, no DFL applied
    3,4,5  cls_P3..P5   (1, HW, nc)          raw logits, no sigmoid applied
    6,7,8  coef_P3..P5  (1, HW, nm)          raw mask coefficients
    9      proto        (1, H/4, W/4, nm)    NHWC

``get_output_details()`` returns entries in that signature order.  Do not sort it.  Shapes are
then used only to CHECK the contract, never to discover it -- and where a check cannot
discriminate (nc == 4, nc == nm) that is reported rather than silently accepted.

The 4-output export (--concat-levels) concatenates within each branch, giving
box_all / cls_all / coef_all / proto at positions 0..3.
"""
from __future__ import annotations


class OutputContractError(RuntimeError):
    """The model's outputs do not match the layout this project's exporter produces."""


def _meanings(n_outputs: int) -> list[str]:
    if n_outputs == 10:
        return ([f"box_P{i}" for i in (3, 4, 5)] + [f"cls_P{i}" for i in (3, 4, 5)]
                + [f"coef_P{i}" for i in (3, 4, 5)] + ["proto"])
    if n_outputs == 4:
        return ["box_all", "cls_all", "coef_all", "proto"]
    raise OutputContractError(
        f"expected 10 outputs (per-level) or 4 (--concat-levels), got {n_outputs}.  This is not "
        f"a model produced by export_seg_onnx.py.")


def describe_outputs(interpreter, nc: int, nm: int = 32, reg_max: int = 1) -> list[dict]:
    """Map each output to its meaning by position, checking shapes where they can discriminate.

    Returns one dict per output in signature order: idx, meaning, shape, and ``checked`` saying
    whether the shape check was able to confirm it.  Raises OutputContractError on a definite
    contradiction -- a wrong model, a reordered export, or an nc the caller got wrong.
    """
    outs = list(interpreter.get_output_details())      # signature order; DO NOT sort
    meanings = _meanings(len(outs))

    # What each meaning's last dimension must be.  None where the contract does not pin it.
    def expected(meaning: str):
        if meaning.startswith("box"):
            return 4 * reg_max
        if meaning.startswith("cls"):
            return nc
        if meaning.startswith("coef"):
            return nm
        return None                                     # proto is identified by rank

    # A check is only evidence when the value it expects is unique among the three BRANCH
    # FAMILIES.  Counting per-level entries instead would see box appearing three times (P3/P4/P5)
    # and call every output ambiguous -- the three levels are not a collision, they are the
    # pyramid.  Collisions are between families: box vs cls at nc == 4*reg_max, cls vs coef at
    # nc == nm.
    family_tail = {"box": 4 * reg_max, "cls": nc, "coef": nm}
    ambiguous = {v for v in family_tail.values()
                 if list(family_tail.values()).count(v) > 1}

    table = []
    for pos, (o, meaning) in enumerate(zip(outs, meanings)):
        shape = [int(x) for x in o["shape"]]
        want = expected(meaning)
        if meaning == "proto":
            if len(shape) != 4:
                raise OutputContractError(
                    f"position {pos} must be proto (rank 4), got shape {shape}")
            checked = True
        elif want in ambiguous:
            # e.g. nc == 4 with reg_max == 1, or nc == nm: the shape cannot tell these apart, so
            # position is doing all the work.  Say so rather than imply the check passed.
            if shape[-1] != want:
                raise OutputContractError(
                    f"position {pos} ({meaning}) should end in {want}, got {shape}")
            checked = False
        else:
            if shape[-1] != want:
                raise OutputContractError(
                    f"position {pos} is labelled {meaning} by the exporter's fixed output order "
                    f"and should end in {want}, but its shape is {shape}.  Either --nc {nc} is "
                    f"wrong for this model, or the export order changed -- do not guess, because "
                    f"a wrong pairing produces plausible numbers rather than an error.")
            checked = True
        scale, zp = o["quantization"]
        table.append({"idx": pos, "meaning": meaning, "shape": shape, "name": o["name"],
                      "scale": float(scale), "zero_point": int(zp), "checked": checked})

    if ambiguous:
        import warnings
        warnings.warn(
            f"nc={nc}, nm={nm}, reg_max={reg_max}: shapes cannot discriminate "
            f"{sorted(ambiguous)}-channel outputs, so the mapping rests entirely on the "
            f"exporter's output order.  That order is correct for models from "
            f"export_seg_onnx.py; it is NOT safe for a model from anywhere else.",
            stacklevel=2)
    return table


def grouped(interpreter, nc: int, nm: int = 32, reg_max: int = 1):
    """describe_outputs(), split into (box, cls, coef, proto) index lists for a decoder."""
    t = describe_outputs(interpreter, nc, nm, reg_max)
    pick = lambda p: [e["idx"] for e in t if e["meaning"].startswith(p)]
    proto = [e["idx"] for e in t if e["meaning"] == "proto"]
    return pick("box"), pick("cls"), pick("coef"), proto[0]
