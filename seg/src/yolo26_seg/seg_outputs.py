"""Identify a segmentation model's output tensors by signature position.

The exporter emits outputs in a fixed order:

    0,1,2  box_P3..P5   (1, HW, 4*reg_max)   raw ltrb in stride units, no DFL applied
    3,4,5  cls_P3..P5   (1, HW, nc)          raw logits, no sigmoid applied
    6,7,8  coef_P3..P5  (1, HW, nm)          raw mask coefficients
    9      proto        (1, H/4, W/4, nm)    NHWC

The 4-output export (--concat-levels) gives box_all / cls_all / coef_all / proto at
positions 0..3.

``get_output_details()`` already returns this order; its ``index`` field is the in-graph
tensor id, not the position, so it must not be sorted.  Shapes are used only to check the
mapping, because they cannot tell branches apart when nc == 4*reg_max or nc == nm.
"""
from __future__ import annotations


class OutputContractError(RuntimeError):
    """The model's outputs do not match the layout export_seg_onnx.py produces."""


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
    outs = list(interpreter.get_output_details())      # signature order; do not sort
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

    # A shape check only confirms a branch when its expected size is unique among the
    # box / cls / coef branches.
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
            # The shape cannot tell these branches apart, so mark it unchecked.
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
