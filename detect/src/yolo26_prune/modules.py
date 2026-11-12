"""Split-free replacements for YOLO26 blocks that chunk a conv output in half.

Why this exists
---------------
``C2f.forward`` (inherited by ``C3k2``) does ``self.cv1(x).chunk(2, 1)`` and
``C2PSA.forward`` does ``self.cv1(x).split((self.c, self.c), dim=1)``.  Both take a
single conv output and cut it in two.  Torch-Pruning's DepGraph cannot prune the two
halves independently -- it is forced to remove the same channel index from both.

The fix is to replace that one conv with two independent 1x1 convs (``cv0`` for the
bypass half, ``cv1`` for the half that feeds ``self.m``) and copy the weights across.
The transform is exactly weight-preserving: the outputs are bitwise identical.

Verified against ultralytics 8.4.121.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from ultralytics.nn.modules import C2f, C2PSA, C3k2, Bottleneck, Conv
from ultralytics.nn.modules.block import C3k, PSABlock

__all__ = ["C3k2_v2", "C2PSA_v2", "Attention_v2", "replace_with_v2", "replace_attention_v2", "count_v2"]

# Attributes attached by ultralytics' parse_model() that the model's forward-by-index
# loop depends on.  These must survive the swap.
_PARSE_ATTRS = ("i", "f", "type", "np")


def _carry_parse_attrs(src: nn.Module, dst: nn.Module) -> None:
    """Copy parse_model metadata (i/f/type/np) from the original module to the new one."""
    for name in _PARSE_ATTRS:
        if hasattr(src, name):
            setattr(dst, name, getattr(src, name))


def _split_cv1_into(src_cv1: Conv, dst_cv0: Conv, dst_cv1: Conv) -> None:
    """Copy the first half of ``src_cv1``'s output channels into ``dst_cv0`` and the
    second half into ``dst_cv1`` -- conv weights plus every BatchNorm buffer.

    ``chunk(2, 1)`` / ``split((c, c), 1)`` yield [first c channels, second c channels],
    and the *second* half is what feeds ``self.m``.  So cv0 <- first half (bypass),
    cv1 <- second half (feeds m).  This ordering matters.
    """
    half = src_cv1.conv.weight.shape[0] // 2
    assert half * 2 == src_cv1.conv.weight.shape[0], "cv1 output channels must be even"

    with torch.no_grad():
        dst_cv0.conv.weight.copy_(src_cv1.conv.weight[:half])
        dst_cv1.conv.weight.copy_(src_cv1.conv.weight[half:])
        if src_cv1.conv.bias is not None:
            dst_cv0.conv.bias.copy_(src_cv1.conv.bias[:half])
            dst_cv1.conv.bias.copy_(src_cv1.conv.bias[half:])
        for buf in ("weight", "bias", "running_mean", "running_var"):
            old = getattr(src_cv1.bn, buf)
            getattr(dst_cv0.bn, buf).copy_(old[:half])
            getattr(dst_cv1.bn, buf).copy_(old[half:])
        # num_batches_tracked is a scalar, shared by both halves
        dst_cv0.bn.num_batches_tracked.copy_(src_cv1.bn.num_batches_tracked)
        dst_cv1.bn.num_batches_tracked.copy_(src_cv1.bn.num_batches_tracked)

    # BN hyperparameters are not parameters -- copy them too or the halves drift.
    for dst in (dst_cv0, dst_cv1):
        dst.bn.eps = src_cv1.bn.eps
        dst.bn.momentum = src_cv1.bn.momentum


class C3k2_v2(nn.Module):
    """``C3k2`` without the ``chunk(2, 1)``.

    Deliberately does NOT subclass ``C2f``: ultralytics' exporter contains
    ``elif isinstance(m, C2f): m.forward = m.forward_split``, which would rebind our
    forward to a method this class does not have.
    """

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, attn=False, g=1, shortcut=True):
        super().__init__()
        self.c = int(c2 * e)
        self.cv0 = Conv(c1, self.c, 1, 1)  # bypass half of the original cv1
        self.cv1 = Conv(c1, self.c, 1, 1)  # half that feeds self.m
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            nn.Sequential(
                Bottleneck(self.c, self.c, shortcut, g),
                PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
            )
            if attn
            else C3k(self.c, self.c, 2, shortcut, g)
            if c3k
            else Bottleneck(self.c, self.c, shortcut, g)
            for _ in range(n)
        )

    def forward(self, x):
        y = [self.cv0(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C2PSA_v2(nn.Module):
    """``C2PSA`` without the ``split((c, c), dim=1)``."""

    def __init__(self, c1, c2, n=1, e=0.5):
        super().__init__()
        assert c1 == c2, "C2PSA requires c1 == c2"
        self.c = int(c1 * e)
        self.cv0 = Conv(c1, self.c, 1, 1)  # -> a (bypass)
        self.cv1 = Conv(c1, self.c, 1, 1)  # -> b (through PSABlocks)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(
            *(PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)) for _ in range(n))
        )

    def forward(self, x):
        a = self.cv0(x)
        b = self.m(self.cv1(x))
        return self.cv2(torch.cat((a, b), 1))


def _build_c3k2_v2(old: C3k2) -> C3k2_v2:
    c1 = old.cv1.conv.in_channels
    c2 = old.cv2.conv.out_channels
    n = len(old.m)
    e = old.c / c2
    # Recover the constructor flags by inspecting what parse_model actually built.
    first = old.m[0]
    attn = isinstance(first, nn.Sequential) and any(isinstance(s, PSABlock) for s in first)
    c3k = isinstance(first, C3k)
    if attn:
        inner = first[0]          # Sequential(Bottleneck, PSABlock)
    elif c3k:
        inner = first.m[0]        # C3k -> its own Bottleneck stack
    else:
        inner = first             # plain Bottleneck
    g = inner.cv2.conv.groups
    shortcut = getattr(inner, "add", True)

    new = C3k2_v2(c1, c2, n=n, c3k=c3k, e=e, attn=attn, g=g, shortcut=shortcut)
    new.cv2 = old.cv2             # reuse by reference -- identical module
    new.m = old.m
    _split_cv1_into(old.cv1, new.cv0, new.cv1)
    _carry_parse_attrs(old, new)
    return new


def _build_c2psa_v2(old: C2PSA) -> C2PSA_v2:
    c1 = old.cv1.conv.in_channels
    e = old.c / c1
    new = C2PSA_v2(c1, c1, n=len(old.m), e=e)
    new.cv2 = old.cv2
    new.m = old.m
    _split_cv1_into(old.cv1, new.cv0, new.cv1)
    _carry_parse_attrs(old, new)
    return new


def replace_with_v2(module: nn.Module) -> dict[str, int]:
    """Recursively swap C3k2 -> C3k2_v2 and C2PSA -> C2PSA_v2, in place.

    Returns a count per class so the caller can assert something actually happened.
    C3k2 subclasses C2f, so it must be tested first.
    """
    counts = {"C3k2": 0, "C2PSA": 0}
    for name, child in list(module.named_children()):
        if isinstance(child, C3k2):
            setattr(module, name, _build_c3k2_v2(child))
            counts["C3k2"] += 1
        elif isinstance(child, C2PSA):
            setattr(module, name, _build_c2psa_v2(child))
            counts["C2PSA"] += 1
        else:
            if isinstance(child, C2f):
                raise NotImplementedError(
                    f"Bare C2f found at {name}; YOLO26 should not contain one. "
                    "Add a C2f_v2 if you retarget this code at YOLOv8."
                )
            sub = replace_with_v2(child)
            counts["C3k2"] += sub["C3k2"]
            counts["C2PSA"] += sub["C2PSA"]
    return counts


def count_v2(module: nn.Module) -> dict[str, int]:
    """Count how many _v2 blocks a model currently holds."""
    return {
        "C3k2_v2": sum(isinstance(m, C3k2_v2) for m in module.modules()),
        "C2PSA_v2": sum(isinstance(m, C2PSA_v2) for m in module.modules()),
    }


# ======================================================================================
# Attention without the qkv split -- required to get a TFLite graph at all
# ======================================================================================
class Attention_v2(nn.Module):
    """``Attention`` with ``qkv`` expanded into three independent convs.

    Stock ``Attention.forward`` does::

        qkv = self.qkv(x)                                   # (B, h, H, W)
        q, k, v = qkv.view(B, num_heads, key_dim*2 + head_dim, N).split(
            [key_dim, key_dim, head_dim], dim=2)

    TFLite cannot lower that split natively -- the converter emits ``FlexSplitV``
    (its size_splits arrive as int64 while TFLite's SPLIT_V wants int32), and a Flex op
    cannot run under TFLite-Micro at all, let alone on Ethos-U.  So the whole INT8 export
    dies on it.

    Splitting the conv instead of the tensor is the same trick used for C3k2/C2PSA, and is
    likewise exactly weight-preserving.

    Channel ordering matters: qkv is laid out head-major as
    ``[h0: kd q, kd k, hd v][h1: ...]``, and ``self.pe`` is a depthwise conv over v in that
    same order, so the gather below must keep it.
    """

    def __init__(self, dim: int, num_heads: int, key_dim: int, head_dim: int, scale: float):
        super().__init__()
        self.num_heads, self.key_dim, self.head_dim, self.scale = num_heads, key_dim, head_dim, scale
        self.q = Conv(dim, key_dim * num_heads, 1, act=False)
        self.k = Conv(dim, key_dim * num_heads, 1, act=False)
        self.v = Conv(dim, head_dim * num_heads, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        q = self.q(x).view(B, self.num_heads, self.key_dim, N)
        k = self.k(x).view(B, self.num_heads, self.key_dim, N)
        v = self.v(x).view(B, self.num_heads, self.head_dim, N)
        attn = (q * self.scale).transpose(-2, -1) @ k
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        return self.proj(x)


def _build_attention_v2(old) -> "Attention_v2":
    nh, kd, hd = old.num_heads, old.key_dim, old.head_dim
    dim = old.proj.conv.in_channels
    new = Attention_v2(dim, nh, kd, hd, old.scale)

    stride = 2 * kd + hd
    q_idx = [h * stride + i for h in range(nh) for i in range(kd)]
    k_idx = [h * stride + kd + i for h in range(nh) for i in range(kd)]
    v_idx = [h * stride + 2 * kd + i for h in range(nh) for i in range(hd)]

    with torch.no_grad():
        for dst, idx in ((new.q, q_idx), (new.k, k_idx), (new.v, v_idx)):
            sel = torch.as_tensor(idx, dtype=torch.long)
            dst.conv.weight.copy_(old.qkv.conv.weight[sel])
            if old.qkv.conv.bias is not None:
                dst.conv.bias.copy_(old.qkv.conv.bias[sel])
            for buf in ("weight", "bias", "running_mean", "running_var"):
                getattr(dst.bn, buf).copy_(getattr(old.qkv.bn, buf)[sel])
            dst.bn.num_batches_tracked.copy_(old.qkv.bn.num_batches_tracked)
            dst.bn.eps, dst.bn.momentum = old.qkv.bn.eps, old.qkv.bn.momentum
    new.proj, new.pe = old.proj, old.pe          # unchanged, reuse by reference
    return new


def replace_attention_v2(module: nn.Module) -> int:
    """Recursively swap Attention -> Attention_v2, in place. Returns the count."""
    from ultralytics.nn.modules.block import Attention

    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, Attention):
            setattr(module, name, _build_attention_v2(child))
            n += 1
        else:
            n += replace_attention_v2(child)
    return n
