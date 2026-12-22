#!/usr/bin/env python
"""Build the INT8 calibration data (.npy) for onnx_to_int8_tflite.py.

    python scripts/generate_calib_data.py --img-dir images/ --imgsz 320 -o calib.npy

Images are letterboxed as in validation and saved as float32 RGB NHWC in [0, 1],
shape (N, imgsz, imgsz, 3). Use images that resemble what the device will see.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from ultralytics.data.augment import LetterBox


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True,
                    help="directory of calibration images (*.jpg)")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--n-img", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()

    out = Path(args.out or f"calib_{args.imgsz}_n{args.n_img}_rgb.npy")
    files = sorted(Path(args.img_dir).glob("*.jpg"))
    assert files, f"no jpg under {args.img_dir}"
    random.Random(args.seed).shuffle(files)
    files = files[: args.n_img]

    lb = LetterBox((args.imgsz, args.imgsz), auto=False, scale_fill=False, center=True, scaleup=True)
    buf = np.empty((len(files), args.imgsz, args.imgsz, 3), dtype=np.float32)
    for i, f in enumerate(files):
        im = cv2.imread(str(f))                       # BGR HWC uint8
        assert im is not None, f"failed to read {f}"
        im = lb(image=im)                             # letterboxed to imgsz, still BGR
        buf[i] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    np.save(out, buf)
    print(f"wrote {out}  shape={buf.shape}  dtype={buf.dtype}  "
          f"range=[{buf.min():.3f}, {buf.max():.3f}]  size={out.stat().st_size/1e6:.1f} MB")
    print(f"images sampled from {args.img_dir} (seed={args.seed})")


if __name__ == "__main__":
    main()
