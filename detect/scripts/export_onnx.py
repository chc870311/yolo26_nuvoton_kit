#!/usr/bin/env python
"""Export a YOLO26 checkpoint to ONNX with six separate raw outputs.

    python scripts/export_onnx.py --weights model.pt --imgsz 320 --v2

Steps: drop the one2one head, fuse Conv+BN, export with the 6-output forward, then verify
the graph against PyTorch. Output layout expected by the on-device post-processing:

    outputs[0..2]  box  P3,P4,P5   (1, H*W, 4)    raw ltrb distances in stride units
    outputs[3..5]  cls  P3,P4,P5   (1, H*W, nc)   raw logits, no sigmoid
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Import yolo26_prune from this repo's src/ rather than from any installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from ultralytics.nn.tasks import load_checkpoint

from yolo26_prune import assert_one2many_alive, prepare_separate_outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--out", default=None)
    # Opset 14 or later keeps HardSwish as one operator; older opsets split it into four.
    ap.add_argument("--opset", type=int, default=14)
    ap.add_argument("--no-simplify", action="store_true")
    ap.add_argument("--v2", action="store_true",
                    help="apply the split-free _v2 transform first (what a pruned model already has)")
    ap.add_argument("--single-output", action="store_true",
                    help="export the stock concatenated head (1, nc+4, anchors) instead of the "
                         "6 separate raw outputs; for comparison only")
    ap.add_argument("--no-tf-wrapper", action="store_true",
                    help="single-output only: skip ultralytics' grid-size box normalization")
    ap.add_argument("--keep-attn-split", action="store_true",
                    help="leave Attention's qkv split in place (INT8 TFLite conversion will fail; "
                         "for diagnosis only)")
    args = ap.parse_args()

    out = Path(args.out or Path(args.weights).with_suffix("").name + f"_sep{args.imgsz}.onnx")
    out.parent.mkdir(parents=True, exist_ok=True)

    model, _ = load_checkpoint(args.weights)
    model = model.float().cpu().eval()
    assert_one2many_alive(model, where="export start")

    if args.v2:
        from yolo26_prune import replace_with_v2
        print(f"_v2 transform: {replace_with_v2(model)}")

    if not args.keep_attn_split:
        # qkv.split() becomes FlexSplitV, which TFLite Micro cannot run; replace it with
        # three equivalent convs.
        from yolo26_prune import replace_attention_v2
        print(f"attention: {replace_attention_v2(model)} x Attention -> Attention_v2")

    det = model.model[-1]
    nc, reg_max, strides = det.nc, det.reg_max, det.stride.tolist()
    print(f"nc={nc}  reg_max={reg_max}  strides={strides}")

    if args.single_output:
        # Stock ultralytics head: decoded boxes and sigmoid class scores in one tensor.
        det._end2end = False
        det.export = True
        det.format = "tflite"
        if not args.no_tf_wrapper:
            # Normalize boxes by grid size, as ultralytics' own TFLite export does.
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

    # Verify the exported graph structurally and numerically.
    import onnx
    g = onnx.load(str(out))
    ops = sorted({n.op_type for n in g.graph.node})
    print(f"\nONNX ops ({len(ops)}): {', '.join(ops)}")
    # The decode/NMS tail must be gone. Softmax is expected: it comes from attention.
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
        # Relative error, because output magnitudes differ between the two export modes.
        errs = []
        for a, b in zip(ref, got):
            a = a.detach().numpy()
            errs.append(float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-9)))
        print(f"max relative |torch - onnx| per output: {['%.2e' % e for e in errs]}")
        # Tolerance allows for FP32 reordering noise in ONNX Runtime.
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
