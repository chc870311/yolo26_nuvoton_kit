#!/usr/bin/env python
"""Export a YOLO26-seg checkpoint to ONNX with TEN separate raw outputs.

Runs in the training env (yolo26_prune).

Built from the detection project's scripts/export_onnx.py.  Everything about WHY we do not
use ultralytics' ``Exporter``, why one2one has to be deleted, and why the qkv split has to
go, carries over unchanged.  What is new is the segmentation head.

Cut point -- this is the contract the M55 postprocessor must match:

    outputs[0..2]  box_p3..p5    (1, H*W, 4*reg_max)  raw ltrb, STRIDE UNITS
    outputs[3..5]  cls_p3..p5    (1, H*W, nc)         raw logits, NO sigmoid
    outputs[6..8]  coef_p3..p5   (1, H*W, nm)         raw mask coefficients
    outputs[9]     proto         (1, H/4, W/4, nm)    NHWC

For YOLO26 ``reg_max == 1``, so the box tensor is 4 channels of direct regression and
there is NO 16-bin DFL softmax for the M55 to undo -- unlike YOLOv8-seg, which is what the
customer's own checkpoint is.  This is one of the reasons the detection project's
postprocessor ports to this model and would not have ported to theirs.

``mask = sigmoid(coef @ proto)`` is deliberately NOT in the graph.  It multiplies two
tensors that are both computed at runtime; the Ethos-U55 MAC array only convolves against
constant weights, so it would fall back to the Cortex-M55 anyway -- and doing it in C means
it runs only for the boxes that survive, not for every anchor.

``proto.semseg`` is dropped: it is a training-only auxiliary semantic head (Proto26.fuse()
nulls it) and nothing downstream reads it.
"""

from __future__ import annotations

import argparse
import collections
import sys
import types
from pathlib import Path

import torch
from ultralytics.nn.modules import Segment
from ultralytics.nn.modules.block import Proto26
from ultralytics.nn.tasks import load_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yolo26_seg import assert_one2many_alive, replace_attention_v2, replace_with_v2, swap_silu_to


# --concat-levels, set in main().  A module global rather than an attribute because the forward
# below is bound onto the head as a method and the flag has to reach it either way.
CONCAT_LEVELS = False


def _separate_seg_forward(self, x):
    """Raw 10-output head: no decode, no sigmoid, no proto@coeff, no semseg.

    With CONCAT_LEVELS the three levels of each branch are concatenated along the anchor axis,
    giving FOUR outputs instead of ten.  That is an experiment, not a deployment shape: the whole
    point of ten is that every output then carries its OWN quantisation scale, and concatenating
    forces one shared scale per branch.  See RESULTS.md 5.20.
    """
    def bhwc(t):  # BCHW -> (B, H*W, C), matching OpenNuvoton's on-device tensor layout
        return t.permute(0, 2, 3, 1).reshape(t.shape[0], -1, t.shape[1])

    box = [bhwc(self.cv2[i](x[i])) for i in range(self.nl)]
    cls = [bhwc(self.cv3[i](x[i])) for i in range(self.nl)]
    coef = [bhwc(self.cv4[i](x[i])) for i in range(self.nl)]
    proto = self.proto(x) if isinstance(self.proto, Proto26) else self.proto(x[0])
    # NHWC so onnx2tf's NCHW->NHWC pass folds the transpose away instead of emitting one
    proto = proto.permute(0, 2, 3, 1)
    if CONCAT_LEVELS:
        # dim=1 is the anchor axis, so P3|P4|P5 stay in that order and split back at
        # 1600/400/100 for @320 -- which is what the evaluator does.
        return [torch.cat(box, 1), torch.cat(cls, 1), torch.cat(coef, 1), proto]
    return box + cls + coef + [proto]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--out", default=None)
    # opset 14 or later: 13 silently lowers HardSwish into four nodes (Add/Clip/Div/Mul),
    # which Vela then cannot fuse into one HARD_SWISH.
    ap.add_argument("--opset", type=int, default=14)
    ap.add_argument("--act", default=None, choices=["hardswish", "relu6", "relu", "tanh", "leakyrelu"],
                    help="swap activations before export -- for MEASURING arena/cycles only; "
                         "accuracy is meaningless unless the weights were TRAINED with it")
    ap.add_argument("--v2", action="store_true",
                    help="apply the split-free _v2 transform first (a pruned model already has it)")
    ap.add_argument("--no-simplify", action="store_true")
    ap.add_argument("--concat-levels", action="store_true",
                    help="EXPERIMENT (RESULTS.md 5.20), not for deployment: concatenate the three "
                         "levels inside each branch -> 4 outputs instead of 10, which forces one "
                         "shared quantisation scale per branch instead of one per level.")
    args = ap.parse_args()
    global CONCAT_LEVELS
    CONCAT_LEVELS = args.concat_levels          # the forward reads this; without it the flag
    if CONCAT_LEVELS:                           # would parse and then silently do nothing
        print("--concat-levels: 4 outputs, one shared quantisation scale per branch")

    out = Path(args.out or f"runs/onnx/{Path(args.weights).stem}_sep{args.imgsz}.onnx")
    out.parent.mkdir(parents=True, exist_ok=True)

    model, _ = load_checkpoint(args.weights)
    model = model.float().cpu().eval()
    assert_one2many_alive(model, where="export start")

    seg = model.model[-1]
    assert isinstance(seg, Segment), f"expected a Segment head, got {type(seg).__name__}"
    print(f"nc={seg.nc}  reg_max={seg.reg_max}  nm={seg.nm}  npr={seg.npr}  "
          f"strides={seg.stride.tolist()}  proto={type(seg.proto).__name__}")

    if args.v2:
        print(f"_v2 transform: {replace_with_v2(model)}")

    # Attention's qkv.split() lowers to FlexSplitV, which TFLite-Micro (and therefore
    # Ethos-U) cannot run at all -- the INT8 conversion dies on it.  Expanding qkv into
    # three convs is weight-preserving.
    print(f"attention: {replace_attention_v2(model)} x Attention -> Attention_v2")

    if args.act:
        n = swap_silu_to(model, args.act)
        print(f"activation: {n} x SiLU -> {args.act}  (WEIGHTS NOT RETRAINED FOR IT)")

    # Deleting one2one is not just a size saving: Detect.end2end is
    # `getattr(self, "_end2end", True) and hasattr(self, "one2one")`, and BaseModel.fuse()
    # calls Detect.fuse() -- `self.cv2 = self.cv3 = self.cv4 = None` -- on any end2end
    # model.  Remove the attributes and end2end goes False, so fuse() skips the head.
    for attr in ("one2one_cv2", "one2one_cv3", "one2one_cv4"):
        if hasattr(seg, attr):
            delattr(seg, attr)
    seg._end2end = False
    assert seg.end2end is False, "end2end still True; BaseModel.fuse() would kill the head"

    # Training-only auxiliary semantic head; nothing downstream reads it.
    if getattr(seg.proto, "semseg", None) is not None:
        seg.proto.semseg = None
        print("dropped proto.semseg (training-only auxiliary head)")

    seg.forward = types.MethodType(_separate_seg_forward, seg)
    model.fuse()                                   # Conv+BN folding; this is what makes INT8 sane
    assert_one2many_alive(model, where="after fuse", check_semseg=False)
    print("fused Conv+BN, seg head intact")

    dummy = torch.zeros(1, 3, args.imgsz, args.imgsz)
    with torch.no_grad():
        ref = model(dummy)
    if args.concat_levels:
        names = ["box", "cls", "coef", "proto"]
        assert len(ref) == 4, f"expected 4 outputs with --concat-levels, got {len(ref)}"
    else:
        names = ([f"box_p{i+3}" for i in range(seg.nl)]
                 + [f"cls_p{i+3}" for i in range(seg.nl)]
                 + [f"coef_p{i+3}" for i in range(seg.nl)]
                 + ["proto"])
        assert len(ref) == len(names) == 10, f"expected 10 outputs, got {len(ref)}"
    for n, t in zip(names, ref):
        print(f"  {n:<9} {tuple(t.shape)}")

    torch.onnx.export(
        model, dummy, str(out),
        input_names=["images"], output_names=names,
        opset_version=args.opset, do_constant_folding=True, dynamic_axes=None,
    )
    print(f"wrote {out}  ({out.stat().st_size/1e6:.2f} MB)")

    if not args.no_simplify:
        import onnx
        from onnxsim import simplify
        m = onnx.load(str(out))
        m2, ok = simplify(m)
        if ok:
            onnx.save(m2, str(out))
            print(f"simplified -> {out.stat().st_size/1e6:.2f} MB")
        else:
            print("onnxsim reported failure; keeping unsimplified graph")

    # ---- structural check ---------------------------------------------------------
    import onnx
    g = onnx.load(str(out))
    cnt = collections.Counter(n.op_type for n in g.graph.node)
    print(f"\nONNX ops ({sum(cnt.values())} nodes): {dict(sorted(cnt.items(), key=lambda kv: -kv[1]))}")

    # Sigmoid/Mul are NOT the tail: SiLU lowers to exactly that pair, which is the whole
    # reason for HardSwish (one NPU op instead of two).  Softmax IS expected -- C2PSA's
    # attention has one -- and is unrelated to DFL, which is Identity at reg_max=1.
    tail = {"TopK", "NonMaxSuppression", "GatherND", "Mod", "ArgMax"} & set(cnt)
    print(f"decode/NMS tail ops: {sorted(tail) if tail else 'none  <-- good'}")
    assert not tail, f"graph still contains the decode tail: {sorted(tail)}"
    silu = min(cnt.get("Sigmoid", 0), cnt.get("Mul", 0))
    print(f"SiLU pairs (Sigmoid+Mul, 2 NPU ops each): {silu}")

    fb = {o: cnt[o] for o in sorted({"Div", "Gather", "Shape", "Cast", "Floor",
                                     "Range", "Equal", "Where", "Split"} & set(cnt))}
    print(f"likely CPU-fallback ops: {fb if fb else 'none  <-- good'}")
    print(f"MatMul x{cnt.get('MatMul', 0)} (attention -- these become BATCH_MATMUL, watch Vela)")
    print(f"graph outputs: {[o.name for o in g.graph.output]}")

    # ---- numerical check ----------------------------------------------------------
    import numpy as np
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"images": dummy.numpy()})
    errs = [float(np.abs(a.detach().numpy() - b).max() / max(np.abs(a.detach().numpy()).max(), 1e-9))
            for a, b in zip(ref, got)]
    print(f"max relative |torch - onnx|: {['%.2e' % e for e in errs]}")
    assert max(errs) < 1e-4, "ONNX output diverges from PyTorch"
    print("numerical check OK")


if __name__ == "__main__":
    main()
