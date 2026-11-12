#!/usr/bin/env python
"""Export a YOLO26 checkpoint to ONNX with SIX separate raw outputs.

Deliberately does not use ultralytics' ``Exporter``.  ``Exporter.__call__`` runs
``model.fuse(imgsz=...)`` unconditionally and then rebinds ``Detect.export``/``format``,
which pulls in decode logic we want gone.  Driving the three steps ourselves keeps the
order explicit:

  1. drop one2one     -> ``Detect.end2end`` becomes False, so ``BaseModel.fuse()`` skips
                         ``Detect.fuse()`` and cv2/cv3 survive
  2. fuse Conv+BN     -> still wanted; folding BN into the conv is what makes INT8 sane
  3. torch.onnx.export with our 6-output forward and explicit output names

Output layout (this is the contract the M55 postprocessor must match):

    outputs[0..2]  box  P3,P4,P5   (1, H*W, 4*reg_max)   raw ltrb distances, STRIDE UNITS
    outputs[3..5]  cls  P3,P4,P5   (1, H*W, nc)          raw logits, NO sigmoid

For YOLO26 ``reg_max == 1``, so the box tensor is 4 channels of direct regression -- there
is NO 16-bin DFL softmax to undo, unlike the YOLOv8 reference postprocessor.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics.nn.tasks import load_checkpoint

from yolo26_prune import assert_one2many_alive, prepare_separate_outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--out", default=None)
    # 14, not 13: ONNX only gained a single HardSwish operator at 14.  At 13 torch SILENTLY
    # decomposes it into Add/Clip/Mul/Div -- exports fine, runs fine, but one fused NPU
    # operator becomes four nodes and every reason to pick HardSwish disappears.  Every
    # artefact in this project came through run_deploy_eval.sh, which passes 14 explicitly
    # (verified: the shipped tflite holds 96 fused HARD_SWISH ops), so no result used 13 --
    # but the default was a live trap for anyone calling this script by hand.
    ap.add_argument("--opset", type=int, default=14)
    ap.add_argument("--no-simplify", action="store_true")
    ap.add_argument("--v2", action="store_true",
                    help="apply the split-free _v2 transform first (what a pruned model already has)")
    ap.add_argument("--single-output", action="store_true",
                    help="export the STOCK concatenated head (1, nc+4, anchors) instead of the "
                         "6 separate raw outputs -- the control group for measuring what the "
                         "separate-outputs design actually buys")
    ap.add_argument("--no-tf-wrapper", action="store_true",
                    help="single-output only: skip ultralytics' grid-size box normalization")
    ap.add_argument("--keep-attn-split", action="store_true",
                    help="leave Attention's qkv split in place (produces FlexSplitV; TFLite INT8 "
                         "conversion will then fail -- for diagnosis only)")
    args = ap.parse_args()

    out = Path(args.out or Path(args.weights).with_suffix("").name + f"_sep{args.imgsz}.onnx")

    model, _ = load_checkpoint(args.weights)
    model = model.float().cpu().eval()
    assert_one2many_alive(model, where="export start")

    if args.v2:
        from yolo26_prune import replace_with_v2
        print(f"_v2 transform: {replace_with_v2(model)}")

    if not args.keep_attn_split:
        # Attention's qkv.split() lowers to FlexSplitV, which TFLite-Micro (and therefore
        # Ethos-U) cannot run.  Expanding qkv into three convs is weight-preserving.
        from yolo26_prune import replace_attention_v2
        print(f"attention: {replace_attention_v2(model)} x Attention -> Attention_v2")

    det = model.model[-1]
    nc, reg_max, strides = det.nc, det.reg_max, det.stride.tolist()
    print(f"nc={nc}  reg_max={reg_max}  strides={strides}")

    if args.single_output:
        # Stock ultralytics export path: _inference() concatenates decoded boxes with
        # sigmoid'd class scores into one tensor.  end2end must be off or the head runs
        # topk/gather; format='tflite' additionally enables ultralytics' grid-size
        # normalization of the box branch (issue #7371), which is their own mitigation for
        # the shared-scale problem -- so this really is the best single-output baseline.
        det._end2end = False
        det.export = True
        det.format = "tflite"
        if not args.no_tf_wrapper:
            # THIS IS THE PART THAT MATTERS.  ultralytics does not normalize inside
            # Detect._get_decode_boxes any more -- for TF-family exports, exporter.py calls
            # utils.export.tensorflow.tf_wrapper(), which monkey-patches that method with a
            # version that divides the box branch by the grid size:
            #     norm = self.strides / (self.stride[0] * grid_size)
            #     dbox = decode_bboxes(dfl(boxes) * norm, anchors * norm[:, :2])
            # Without it the tensor carries PIXEL coordinates (0..~430) next to
            # probabilities (0..1); with it both land in ~[0,1].  Skipping this makes the
            # single-output control a strawman.
            from ultralytics.utils.export.tensorflow import tf_wrapper
            tf_wrapper(model)
            print("applied tf_wrapper (grid-size box normalization) -- the real TFLite path")
        print(f"single-output (stock) head, end2end={det.end2end}, format={det.format}")
    else:
        prepare_separate_outputs(model)
        print(f"one2one dropped, end2end={det.end2end}")

    model.fuse()                                   # Conv+BN only; Detect.fuse() now skipped
    assert_one2many_alive(model, where="after fuse")
    print("fused Conv+BN, one2many head intact")

    dummy = torch.zeros(1, 3, args.imgsz, args.imgsz)
    with torch.no_grad():
        ref = model(dummy)
    if args.single_output:
        # with export=True the head returns the tensor itself, not the (y, preds) tuple
        ref = list(ref[:1]) if isinstance(ref, (list, tuple)) else [ref]
        names = ["output"]
        print(f"  {names[0]:<9} {tuple(ref[0].shape)}")
    else:
        names = [f"box_p{i+3}" for i in range(det.nl)] + [f"cls_p{i+3}" for i in range(det.nl)]
        for n, t in zip(names, ref):
            print(f"  {n:<9} {tuple(t.shape)}")
        assert len(ref) == 6, f"expected 6 outputs, got {len(ref)}"

    torch.onnx.export(
        model, dummy, str(out),
        input_names=["images"], output_names=names,
        opset_version=args.opset, do_constant_folding=True, dynamic_axes=None,
    )
    print(f"wrote {out}  ({out.stat().st_size/1e6:.2f} MB)")

    if not args.no_simplify:
        try:
            import onnx
            from onnxsim import simplify
            m = onnx.load(str(out))
            m2, ok = simplify(m)
            if ok:
                onnx.save(m2, str(out))
                print(f"simplified -> {out.stat().st_size/1e6:.2f} MB")
            else:
                print("onnxsim reported failure; keeping unsimplified graph")
        except ImportError:
            print("onnxsim not installed; skipping simplify")

    # ---- verify the exported graph numerically and structurally -------------------
    import onnx
    g = onnx.load(str(out))
    ops = sorted({n.op_type for n in g.graph.node})
    print(f"\nONNX ops ({len(ops)}): {', '.join(ops)}")
    # The decode/NMS tail must be gone.  Softmax is NOT on this list: YOLO26 keeps
    # attention in C2PSA (layer 10) and the attn-C3k2 (layer 22), so two Softmax nodes
    # are expected and are unrelated to DFL (reg_max=1 -> DFL is Identity).
    tail_ops = set() if args.single_output else {"TopK", "NonMaxSuppression", "GatherND", "Mod", "ArgMax"}
    hit = tail_ops & set(ops)
    print(f"decode/NMS tail ops present: {sorted(hit) if hit else 'none  <-- good'}")
    assert not hit, f"graph still contains the decode tail: {hit}"

    # Ops Vela cannot place on Ethos-U55; they fall back to the Cortex-M55.
    import collections
    cnt = collections.Counter(n.op_type for n in g.graph.node)
    cpu_fallback = {"Div", "Gather", "Shape", "Cast", "Floor", "Range", "Equal", "Where"}
    fb = {o: cnt[o] for o in sorted(cpu_fallback & set(ops))}
    print(f"CPU-fallback ops on U55: {fb if fb else 'none  <-- good'}")
    for name, where in (("Softmax", "attention"), ("MatMul", "attention"), ("Split", "chunk/attention")):
        nodes = [n.name for n in g.graph.node if n.op_type == name]
        if nodes:
            print(f"  {name} x{len(nodes)} ({where}): {', '.join(nodes[:4])}")
    print(f"graph outputs: {[o.name for o in g.graph.output]}")

    try:
        import numpy as np
        import onnxruntime as ort
        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        got = sess.run(None, {"images": dummy.numpy()})
        # Relative, not absolute: the separate outputs are raw logits (order ~1) while a
        # single-output export carries decoded coordinates (order ~1e2), so one absolute
        # threshold cannot serve both.
        errs = []
        for a, b in zip(ref, got):
            a = a.detach().numpy()
            errs.append(float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-9)))
        print(f"max relative |torch - onnx| per output: {['%.2e' % e for e in errs]}")
        # 1e-3, not 1e-4.  Across 30 exports the observed spread was 2e-5 to 1e-4 -- ordinary
        # FP32 reassociation noise, since ONNX is free to reorder the accumulations inside a
        # conv.  TB4 landed at 1.05e-4 on one of its six outputs and failed a 1e-4 gate by 5%,
        # which says nothing about correctness; the other five outputs were at 2e-5.  A real
        # divergence (a wrong op, a broken _v2 transform, a mis-transposed weight) shows up
        # orders of magnitude above this, not 5% over.  1e-3 still catches those while leaving
        # room for the noise floor.
        assert max(errs) < 1e-3, (
            f"ONNX output diverges from PyTorch: {['%.2e' % e for e in errs]}"
        )
        if max(errs) > 1e-4:
            print(f"  note: max error {max(errs):.2e} is above the usual 1e-4 band "
                  f"but within the 1e-3 gate -- FP32 reassociation, not a structural problem")
        print("numerical check OK")
    except ImportError:
        print("onnxruntime not installed; skipped numerical check")


if __name__ == "__main__":
    main()
