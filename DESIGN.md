# ComfyUI-MrFlow-Multi — Design Spec

Recreate `Rebels_MrFlow` (ComfyUI port of MrFlow staged sampling, arXiv:2607.01642) for these
model families: **SDXL, Illustrious, Pony, Flux 1, Flux 2, Anima, Z-Image Turbo (ZIT)**.
(Qwen-Image and Z-Image base are already covered upstream — out of scope.)

## Reference code (read these first)

- `~/projects/Rebels_MrFlow/ComfyUI-Rebels-MrFlow/rebels_mrflow_nodes.py` — the pack we're
  recreating: preset nodes, UpscaleEncode node, Refine node calling `comfy.sample.sample_custom`
  with explicit sigmas. Copy its structure, compat shims (`_run_upscale_model`,
  `_fix_latent_channels`), and per-image VAE encode loop.
- `~/projects/MrFlow/` — upstream method. `examples/flux2_mrflow.py`, `examples/zimage_turbo_mrflow.py`,
  `examples/direct_sigma_refine.py`, `mrflow_utils.py` for exact preset numbers.
- `~/projects/comfyui-ref/` — ComfyUI source for API ground truth. Key facts already verified:
  - `comfy/samplers.py:1359` `calculate_sigmas(model_sampling, scheduler_name, steps)`.
  - KSampler denoise truncation (`comfy/samplers.py` `set_steps`):
    `new_steps = int(steps/denoise); sigmas = calculate_sigmas(new_steps)[-(steps+1):]`.
  - `comfy/model_sampling.py`: flow models (`ModelSamplingDiscreteFlow`, `ModelSamplingFlux`,
    `CONST.noise_scaling = sigma*noise + (1-sigma)*latent`) have sigma_max ≈ 1.0.
    Eps discrete models (SDXL family, `ModelSamplingDiscrete`) have sigma_max ≈ 14.6.
  - `comfy.sample.sample_custom(model, noise, cfg, sampler, sigmas, positive, negative, latent, ...)`
    handles noise injection via the model's own `noise_scaling` given model-space sigmas —
    so noise injection is automatically correct for BOTH families **iff sigmas are in the
    model's own sigma space**.

## Core design: family-aware refine sigmas

The Rebels refine node builds sigmas as raw values in (0,1) — valid ONLY for flow models.
Our pack must support eps-prediction SDXL-family too. Refine node gets a `sigma_mode`:

1. `auto` (default): inspect `model.get_model_object("model_sampling").sigma_max`.
   ≤ ~2.0 → flow → `direct_linear`; else → `scheduler`.
2. `direct_linear` / `direct_shifted`: the upstream MrFlow paths, verbatim from Rebels
   (`_linear_sigmas`, `_shifted_sigmas` with flowmatch shift mu=0.25*(steps-1)).
   Raise a clear error if used on a model with sigma_max > 2 (wrong sigma space).
3. `scheduler`: universal path. Add a `scheduler` input (comfy.samplers.KSampler.SCHEDULERS,
   default `normal`; keep `normal` for the refine pass — karras truncation at 1–3 steps
   yields near-zero start sigmas, a no-op refine). Build:
   `new_steps = max(steps, int(steps/denoise)); s = calculate_sigmas(model_sampling, scheduler, new_steps); sigmas = s[-(steps+1):]`
   — identical semantics to KSampler `denoise`, so it is scheduler-consistent for any family.

Everything else (UpscaleEncode, preset plumbing, compat shims) mirrors Rebels 1:1.

## Nodes

- `MrFlowMultiUpscaleEncode` — identical to Rebels' (IMAGE+VAE+UPSCALE_MODEL → upscaled IMAGE + LATENT).
- `MrFlowMultiRefine` — the family-aware refine described above (MODEL, VAE, cond±, LATENT,
  seed, steps, cfg, sampler_name, denoise, sigma_mode, scheduler, print_schedule → LATENT, IMAGE).
- One preset node per family (subclassing a shared base like Rebels'), returning
  (low_w, low_h, target_w, target_h, refine_denoise, stage1_steps, refine_steps, cfg).
  Presets are STARTING POINTS (mark unverified in README); numbers:
  - **SDXL** (`MrFlowSDXLPreset`): native stage1 is 1024-bucket; MrFlow here = fast hires
    (1024 → 2048). Presets: `base_25plus2` {denoise 0.15, stage1 25, refine 2, cfg 6.0},
    `base_30plus3` {denoise 0.20, stage1 30, refine 3, cfg 6.0}. Default target 2048.
  - **Illustrious** (`MrFlowIllustriousPreset`): same arch; cfg 5.5, stage1 26. Same preset shapes.
  - **Pony** (`MrFlowPonyPreset`): cfg 7.0, stage1 26.
  - **Flux 1** (`MrFlowFlux1Preset`): from upstream `flux1_mrflow.py`: dev `12plus1`
    {denoise 0.12, stage1 12, refine 1, cfg 1.0}, dev `20plus1` {0.12, 20, 1, 1.0},
    schnell `4plus1` {0.11, 4, 1, 1.0}. (FluxGuidance lives in conditioning — README note.)
  - **Flux 2** (`MrFlowFlux2Preset`): from upstream `examples/flux2_mrflow.py` — use its exact
    numbers; klein-distilled preset cfg 1.0, base preset cfg per upstream.
  - **Anima** (`MrFlowAnimaPreset`): flow-matching 2B (Qwen-3 0.6B TE). `base_16plus1`
    {denoise 0.12, stage1 16, refine 1, cfg 4.0}, `base_24plus1` {0.15, 24, 1, cfg 4.5}.
  - **ZIT** (`MrFlowZITPreset`): copy Rebels verbatim: `9plus1` {0.11, 9, 1, 1.0},
    `9plus2` {0.13, 9, 2, 1.0}, `12plus1` {0.11, 12, 1, 1.0}.

Node pack layout (installable custom node):

```
ComfyUI-MrFlow-Multi/
  __init__.py            # NODE_CLASS_MAPPINGS / NODE_DISPLAY_NAME_MAPPINGS re-export
  mrflow_multi_nodes.py
  requirements.txt       # empty or comments only (no deps beyond ComfyUI)
  README.md
workflows/               # one 2x workflow JSON per family, adapted from Rebels' JSONs
tests/
  test_sigmas.py         # pure-torch unit tests, NO comfy import (copy sigma fns or import via package with comfy stubbed)
DESIGN.md
```

## Tests (must run with only torch installed)

`tests/test_sigmas.py`, runnable via `uv run --with torch --with pytest pytest tests/`:

- direct_linear/shifted: endpoints == (denoise, 0), monotonic decreasing, len == steps+1,
  steps==1 special case.
- scheduler mode: stub a fake ModelSamplingDiscrete-like object OR vendor the truncation
  logic into a pure function `truncate_for_denoise(full_sigmas, steps)` that the node uses;
  test that (a) len == steps+1, (b) tail of full schedule, (c) last == 0.
- flow-detection heuristic: sigma_max 1.0 → flow, 14.6 → eps.
- Guard: direct mode on sigma_max 14.6 model raises ValueError.
  Structure node file so sigma math lives in pure functions at top (no comfy imports needed
  to import THEM — e.g. keep them in a separate `mrflow_multi_sigmas.py` imported by both
  the node file and tests).

## Workflows

Adapt `~/projects/Rebels_MrFlow/*.json` node graphs: swap Rebels node class names for ours,
one `<family>_2x_mrflow.json` per family. Flux workflows include FluxGuidance node.
SDXL-family workflows: KSampler stage1 at 1024 bucket, dpmpp_2m + karras, negative prompt wired.
Flow-family: euler + simple/normal, cfg from preset.

## Constraints

- Apache-2.0 license (match upstream), credit MrFlow authors + RealRebelAI in headers.
- No personal info in code/headers.
- Python only, no deps beyond ComfyUI + torch.
- Compat shims from Rebels retained (V3 classmethod vs legacy upscale node, fix_empty_latent_channels arity).
