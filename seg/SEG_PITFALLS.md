# Segmentation-only pitfalls — every one of these fails silently

Entries for the merged `CLAUDE.md`. The filter is deliberate: **only things that are specific to
segmentation AND produce a wrong result without an error message.** Anything that raises, or that
detection shares, is left out.

Format per entry: what goes wrong → a concrete instance.

---

### 1. `cv4` and `proto.cv3` must stay the same width, and DepGraph cannot see that they must

The mask is `sigmoid(coef @ proto)`, and that multiply is **deliberately outside the NPU graph**
(the U55's MAC array only does convolutions with constant weights). So no edge connects the
coefficient branch to the prototype branch, and the pruner is free to cut one to 24 and the other
to 16.

**It does not raise.** Export succeeds, Vela compiles, and the board multiplies mismatched
tensors. Both are pinned in `build_ignored_layers` under **all** head modes.

---

### 2. `Proto26.semseg` is invisible to the dependency graph

It only returns a tensor when `training=True`, and torch-pruning traces in eval mode. So its
`in_channels` never follows the upstream narrowing.

**The failure lands on the first fine-tune batch, after pruning and export have both succeeded** —
far enough from the cause to look like a training bug. `patches.py`'s tracing forward emits the
semseg output so the graph sees it.

---

### 3. `dw_free` does not protect the prototype branch's `ConvTranspose2d`

The rule is "freeze every `nn.Conv2d` in the head except depthwise ones". `nn.ConvTranspose2d` is
**not a subclass of `nn.Conv2d`**, so the rule never matches it and its output channels get pruned
(64 → 40 at ratio 0.30).

This is an accident that happens to help — that tensor is the largest in the model (80×80) and
cutting it is where `dw_free`'s SRAM advantage comes from. **Do not "fix" it.** `pruner.py` carries
a comment saying so, because it reads like a bug to anyone tidying the rule.

---

### 4. P3 cannot be pruned under `dw_free`, for a reason that is not in `dw_free`'s definition

The prototype branch adds P3 to `feat_refine`'s output. `feat_refine` is frozen, so it holds P3's
group at full width from the other side.

**Nothing reports this**; P3 simply comes out unpruned while every other neck level narrows, and a
width audit that does not know why will score it as a pruner failure.

---

### 5. Output tensors must be identified by signature position, never by shape

With `reg_max=1` a box tensor is `(1, HW, 4)`. So shape-based identification works at `nc=80` and
breaks by construction at **`nc=4`** (box collides with cls) and **`nc=32`** (cls collides with the
mask coefficients) — both of which arise as soon as someone trains on their own dataset.

Two real failures in this project:
- sorting `get_output_details()` by `index` — that field is the **in-graph tensor id**, not the
  signature position. Produced a manifest whose every value was individually right and whose
  meaning-to-tensor pairing was wrong. A board using it would dequantise `box_P4` with `cls_P3`'s
  scale and emit plausible wrong boxes.
- grouping by last dimension — works at `nc=80`, cannot work at `nc=4`.

`src/yolo26_seg/seg_outputs.py` is the correct implementation: take `get_output_details()` in
signature order, **do not sort**, use shapes only to *check* the contract, and warn explicitly when
`nc` makes the check unable to discriminate.

---

### 6. Export must pass `--v2`, or `C3k2`'s `chunk(2,1)` survives into TFLite

Without it the graph keeps a `Split`, which becomes `FlexSplitV` — an op the board cannot run.
Vela reports success; the failure appears only on device.

---

### 7. ONNX opset must be 14

At opset 13 HardSwish is silently decomposed into four separate nodes, and the activation that was
chosen for being a single NPU operator stops being one. Nothing warns.

---

### 8. Do not call `.val()` on a model you still intend to use

Non-training validation runs `AutoBackend(fuse=True)` → `Detect.fuse()`, which sets
`self.cv2 = self.cv3 = None` **in place**. Afterwards the model raises nothing and returns an empty
dict.

---

### 9. `YOLO(...).train()` rebuilds the model from yaml and discards an activation swap

The swap must happen after `get_model`, which is what `ActSwapTrainer` is for. Otherwise training
silently proceeds with SiLU while the log says nothing — and SiLU is two NPU operators where
HardSwish is one, so the arena and latency figures are for a model you did not intend to build.

---

### 10. Two post-processors for one model is the defect; two models with one each is fine

The quantisation gap `FP32 − INT8` is only clean when both sides run the **same** decode path. This
project measured a cross-pipeline offset of +0.0004 to +0.0042 mask mAP — the size of the decision
threshold — purely from scoring one model with two different post-processors, and the offset varies
**per run**, so no correction factor can absorb it.

The corollary matters for a toolkit: a single-class evaluator and an 80-class evaluator having
separate decoders is correct. What must never happen is one model being decoded two ways.
