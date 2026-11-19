"""YOLO26n structured pruning for Nuvoton M55M1 (Cortex-M55 + Ethos-U55-256).

Pinned to a specific ultralytics release on purpose: this package monkey-patches
``Detect.forward``, ``BaseTrainer.save_model`` and ``DetectionTrainer.get_model``, all of
which are internal APIs with no stability guarantee.
"""

from __future__ import annotations

import warnings

import ultralytics

PINNED_ULTRALYTICS = "8.4.121"

if ultralytics.__version__ != PINNED_ULTRALYTICS:
    warnings.warn(
        f"yolo26_prune was written against ultralytics {PINNED_ULTRALYTICS}, "
        f"found {ultralytics.__version__}. The patched internals "
        "(Detect.forward / BaseTrainer.save_model / DetectionTrainer.get_model) may have "
        f"moved. Install ultralytics=={PINNED_ULTRALYTICS} before trusting any result.",
        RuntimeWarning,
        stacklevel=2,
    )

from .activations import count_activations, swap_silu_to, swap_silu_to_relu6          # noqa: E402
from .head import SEPARATE_OUTPUT_LAYOUT, prepare_separate_outputs      # noqa: E402
from .modules import (                                                 # noqa: E402
    Attention_v2,
    C2PSA_v2,
    C3k2_v2,
    count_v2,
    replace_attention_v2,
    replace_with_v2,
)
from .patches import (                                                  # noqa: E402
    Fp32Trainer,
    attach_distill_anneal,
    assert_one2many_alive,
    install_tracing_forward,
    no_half,
    remove_tracing_forward,
)
from .pruner import (  # noqa: E402
    BNFixedGroupTaylor,
    accumulate_detection_grads,
    build_ignored_layers,
    build_pruner,
    force_quantum,
    layer_widths,
)
from .trainer import PrunedDetectionTrainer                             # noqa: E402

__all__ = [
    "C2PSA_v2", "C3k2_v2", "Attention_v2", "replace_with_v2", "replace_attention_v2", "count_v2",
    "swap_silu_to_relu6", "swap_silu_to", "count_activations",
    "prepare_separate_outputs", "SEPARATE_OUTPUT_LAYOUT",
    "no_half", "Fp32Trainer", "install_tracing_forward", "remove_tracing_forward",
    "attach_distill_anneal",
    "assert_one2many_alive",
    "build_ignored_layers", "build_pruner", "layer_widths", "accumulate_detection_grads",
    "force_quantum",
    "BNFixedGroupTaylor",
    "PrunedDetectionTrainer",
]
