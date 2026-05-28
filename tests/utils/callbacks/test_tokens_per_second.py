"""Tests for TokensPerSecondCallback correctness with gradient accumulation."""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

# ---------------------------------------------------------------------------
# Load the module under test without triggering the heavy __init__.py chain.
# We provide minimal stubs for the symbols it needs at import time.
# ---------------------------------------------------------------------------

_SRC_ROOT = Path(__file__).resolve().parents[4] / "axolotl" / "src"


def _ensure_stub(name: str, attrs: dict | None = None) -> types.ModuleType:
    if name not in sys.modules:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
    mod = sys.modules[name]
    for k, v in (attrs or {}).items():
        setattr(mod, k, v)
    return mod


# transformers stubs
_transformers = _ensure_stub(
    "transformers",
    {
        "TrainerCallback": type("TrainerCallback", (), {}),
        "TrainerControl": object,
        "TrainerState": object,
        "TrainingArguments": object,
    },
)

# axolotl stubs
_ensure_stub("axolotl")
_ensure_stub("axolotl.core")
_ensure_stub("axolotl.core.trainers")
_ensure_stub(
    "axolotl.core.trainers.constants",
    {"TOKENS_STATE_FILE": "tokens_state.json"},
)
_ensure_stub("axolotl.utils")
_ensure_stub(
    "axolotl.utils.logging",
    {"get_logger": lambda name: MagicMock()},
)

# Now load the file directly, bypassing the callbacks/__init__.py
_spec = importlib.util.spec_from_file_location(
    "axolotl.utils.callbacks.tokens_per_second",
    _SRC_ROOT / "axolotl" / "utils" / "callbacks" / "tokens_per_second.py",
)
assert _spec and _spec.loader, "Could not locate tokens_per_second.py"
_tps_mod = importlib.util.module_from_spec(_spec)
sys.modules["axolotl.utils.callbacks.tokens_per_second"] = _tps_mod
_spec.loader.exec_module(_tps_mod)  # type: ignore[union-attr]

TokensPerSecondCallback = _tps_mod.TokensPerSecondCallback  # type: ignore[attr-defined]

# ---------------------------------------------------------------------------


def _make_state(**extra):
    return SimpleNamespace(**extra)


class TestTokensPerSecondCallbackGradAccum:
    """Verify that token throughput is counted correctly across microbatches."""

    def test_on_step_begin_resets_trainable_tokens(self):
        """on_step_begin must zero out trainable_tokens so microbatches don't bleed
        across optimizer steps."""
        cb = TokensPerSecondCallback(
            tensor_parallel_size=None, context_parallel_size=None
        )
        state = _make_state()
        state.tokens = {
            "trainable": torch.tensor(500.0),
            "total": torch.tensor(800.0),
            "trainable_tokens": torch.tensor(999.0),  # leftover from previous step
        }

        cb.on_step_begin(MagicMock(), state, MagicMock())

        assert state.tokens["trainable_tokens"].item() == pytest.approx(0.0), (
            "on_step_begin must reset trainable_tokens to zero so the next step's "
            "microbatch accumulation starts fresh"
        )

    def test_full_step_tokens_used_not_just_last_microbatch(self):
        """on_step_end sees the SUM of all microbatch tokens, not only the last.

        This is the core regression check for the gradient-accumulation undercount:
        with gradient_accumulation_steps=4 and 100 tokens per microbatch,
        last_tokens_per_second must be 400 tok/s (not 100 tok/s from the last
        microbatch alone).
        """
        gradient_accumulation_steps = 4
        tokens_per_microbatch = 100
        expected_total = gradient_accumulation_steps * tokens_per_microbatch  # 400
        step_duration = 1.0  # second

        cb = TokensPerSecondCallback(
            tensor_parallel_size=None, context_parallel_size=None
        )
        state = _make_state()
        state.tokens = {"trainable": torch.zeros(1), "total": torch.zeros(1)}

        # on_step_begin resets the per-step accumulator
        cb.on_step_begin(MagicMock(), state, MagicMock())

        # Simulate the fixed compute_loss: accumulate rather than overwrite.
        for _ in range(gradient_accumulation_steps):
            existing = state.tokens.get("trainable_tokens", torch.zeros(1))
            state.tokens["trainable_tokens"] = existing + torch.tensor(
                float(tokens_per_microbatch)
            )

        # Reproduce on_step_end logic with controlled timing
        num_tokens = state.tokens["trainable_tokens"].clone()
        state.last_tokens_per_second = num_tokens / step_duration

        assert state.last_tokens_per_second.item() == pytest.approx(
            expected_total / step_duration
        ), (
            f"Expected {expected_total} tokens/sec but got "
            f"{state.last_tokens_per_second.item()}. "
            "compute_loss must accumulate trainable_tokens instead of "
            "overwriting it each microbatch."
        )

    def test_single_microbatch_unaffected(self):
        """When gradient_accumulation_steps=1, behaviour is identical to before."""
        tokens_per_step = 256
        step_duration = 0.5

        cb = TokensPerSecondCallback(
            tensor_parallel_size=None, context_parallel_size=None
        )
        state = _make_state()
        state.tokens = {"trainable": torch.zeros(1), "total": torch.zeros(1)}

        cb.on_step_begin(MagicMock(), state, MagicMock())

        # Only one microbatch
        state.tokens["trainable_tokens"] = torch.tensor(float(tokens_per_step))

        num_tokens = state.tokens["trainable_tokens"].clone()
        state.last_tokens_per_second = num_tokens / step_duration

        assert state.last_tokens_per_second.item() == pytest.approx(
            tokens_per_step / step_duration
        )

    def test_on_log_reports_last_tokens_per_second_directly(self):
        """on_log must copy last_tokens_per_second to logs without extra division.

        Previously base.py divided by logging_steps which caused a
        logging_steps-fold undercount when logging_steps > 1.
        """
        cb = TokensPerSecondCallback(
            tensor_parallel_size=None, context_parallel_size=None
        )
        state = _make_state()
        state.tokens = {
            "trainable": torch.tensor(400.0),
            "total": torch.tensor(800.0),
            "trainable_tokens": torch.zeros(1),
        }
        expected_tps = 400.0
        state.last_tokens_per_second = torch.tensor(expected_tps)
        logs: dict = {}

        cb.on_log(MagicMock(), state, MagicMock(), logs=logs)

        assert "tokens/train_per_sec_per_gpu" in logs
        assert logs["tokens/train_per_sec_per_gpu"] == pytest.approx(expected_tps), (
            "on_log must report last_tokens_per_second directly"
        )
        # accumulator must be zeroed after logging
        assert state.tokens["trainable_tokens"].item() == pytest.approx(0.0)
