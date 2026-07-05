from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
NODE_DIR = ROOT / "ComfyUI-MrFlow-Multi"
sys.path.insert(0, str(NODE_DIR))

from mrflow_multi_sigmas import (  # noqa: E402
    direct_linear_sigmas,
    direct_shifted_sigmas,
    direct_sigmas_for_sigma_max,
    is_flow_sigma_space,
    resolve_sigma_mode,
    scheduler_step_count,
    truncate_for_denoise,
)


@pytest.mark.parametrize("fn", [direct_linear_sigmas, direct_shifted_sigmas])
def test_direct_sigmas_shape_endpoints_and_monotonic(fn):
    sigmas = fn(0.12, 4)
    assert sigmas.shape == (5,)
    assert sigmas[0].item() == pytest.approx(0.12)
    assert sigmas[-1].item() == pytest.approx(0.0)
    assert torch.all(sigmas[:-1] >= sigmas[1:])


@pytest.mark.parametrize("fn", [direct_linear_sigmas, direct_shifted_sigmas])
def test_direct_sigmas_steps_one_special_case(fn):
    sigmas = fn(0.11, 1)
    assert sigmas.tolist() == pytest.approx([0.11, 0.0])


def test_scheduler_step_count_and_truncate_tail():
    assert scheduler_step_count(3, 0.5) == 6
    full = torch.tensor([10.0, 8.0, 6.0, 4.0, 2.0, 1.0, 0.0])
    truncated = truncate_for_denoise(full, 3)
    assert truncated.shape == (4,)
    assert truncated.tolist() == pytest.approx([4.0, 2.0, 1.0, 0.0])
    assert truncated[-1].item() == pytest.approx(0.0)


def test_flow_detection_heuristic_and_auto_mode():
    assert is_flow_sigma_space(1.0)
    assert not is_flow_sigma_space(14.6)
    assert resolve_sigma_mode("auto", 1.0) == "direct_linear"
    assert resolve_sigma_mode("auto", 14.6) == "scheduler"


def test_direct_mode_rejects_eps_sigma_space():
    with pytest.raises(ValueError, match="sigma_max"):
        direct_sigmas_for_sigma_max(0.15, 2, "direct_linear", 14.6)
