from __future__ import annotations

import math
from typing import Any

import torch


FLOW_SIGMA_MAX_THRESHOLD = 2.0


def _as_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def model_sigma_max(model_sampling: Any) -> float:
    return _as_float(getattr(model_sampling, "sigma_max"))


def is_flow_sigma_space(sigma_max: float, threshold: float = FLOW_SIGMA_MAX_THRESHOLD) -> bool:
    return float(sigma_max) <= threshold


def resolve_sigma_mode(sigma_mode: str, sigma_max: float) -> str:
    if sigma_mode == "auto":
        return "direct_linear" if is_flow_sigma_space(sigma_max) else "scheduler"
    if sigma_mode in {"direct_linear", "direct_shifted", "scheduler"}:
        return sigma_mode
    raise ValueError(f"invalid sigma_mode {sigma_mode!r}")


def guard_direct_sigma_space(sigma_max: float) -> None:
    if not is_flow_sigma_space(sigma_max):
        raise ValueError(
            "direct MrFlow sigma modes require a flow model with sigma_max <= "
            f"{FLOW_SIGMA_MAX_THRESHOLD}; got sigma_max={float(sigma_max):.6g}. "
            "Use sigma_mode='scheduler' for SDXL/eps-prediction models."
        )


def validate_steps(steps: int) -> None:
    if int(steps) <= 0:
        raise ValueError(f"steps must be positive, got {steps}")


def validate_direct_first_sigma(first_sigma: float) -> None:
    if not 0.0 < float(first_sigma) < 1.0:
        raise ValueError(f"direct refine denoise must be in (0, 1), got {first_sigma}")


def validate_scheduler_denoise(denoise: float) -> None:
    if not 0.0 < float(denoise) <= 1.0:
        raise ValueError(f"scheduler refine denoise must be in (0, 1], got {denoise}")


def flowmatch_shift(t: torch.Tensor, mu: float, sigma: float = 1.0) -> torch.Tensor:
    exp_mu = math.exp(float(mu))
    return exp_mu / (exp_mu + (1.0 / t - 1.0) ** float(sigma))


def direct_shifted_sigmas(first_sigma: float, steps: int, device=None) -> torch.Tensor:
    validate_steps(steps)
    validate_direct_first_sigma(first_sigma)
    if int(steps) == 1:
        return torch.tensor([float(first_sigma), 0.0], dtype=torch.float32, device=device)

    base = torch.linspace(1.0, 0.0, int(steps) + 1, dtype=torch.float32, device=device)
    mu = 0.25 * float(int(steps) - 1)
    shifted = flowmatch_shift(base.clamp(1.0e-6, 1.0 - 1.0e-6), mu=mu)
    shifted = shifted - shifted[-1]
    shifted = shifted / shifted[0]
    shifted = shifted * float(first_sigma)
    shifted[0] = float(first_sigma)
    shifted[-1] = 0.0
    return shifted


def direct_linear_sigmas(first_sigma: float, steps: int, device=None) -> torch.Tensor:
    validate_steps(steps)
    validate_direct_first_sigma(first_sigma)
    return torch.linspace(float(first_sigma), 0.0, int(steps) + 1, dtype=torch.float32, device=device)


def direct_sigmas(first_sigma: float, steps: int, mode: str, device=None) -> torch.Tensor:
    if mode == "direct_linear":
        return direct_linear_sigmas(first_sigma, steps, device=device)
    if mode == "direct_shifted":
        return direct_shifted_sigmas(first_sigma, steps, device=device)
    raise ValueError(f"direct sigma mode expected, got {mode!r}")


def direct_sigmas_for_sigma_max(
    first_sigma: float,
    steps: int,
    mode: str,
    sigma_max: float,
    device=None,
) -> torch.Tensor:
    guard_direct_sigma_space(sigma_max)
    return direct_sigmas(first_sigma, steps, mode, device=device)


def scheduler_step_count(steps: int, denoise: float) -> int:
    validate_steps(steps)
    validate_scheduler_denoise(denoise)
    return max(int(steps), int(int(steps) / float(denoise)))


def truncate_for_denoise(full_sigmas: torch.Tensor, steps: int) -> torch.Tensor:
    validate_steps(steps)
    needed = int(steps) + 1
    if full_sigmas.shape[-1] < needed:
        raise ValueError(
            f"full sigma schedule must contain at least {needed} entries; "
            f"got {full_sigmas.shape[-1]}"
        )
    return full_sigmas[-needed:]
