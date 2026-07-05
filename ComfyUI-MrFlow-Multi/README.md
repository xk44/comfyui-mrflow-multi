# ComfyUI-MrFlow-Multi

ComfyUI custom nodes for MrFlow staged sampling across SDXL, Illustrious, Pony,
Flux, SD3.x, PixArt, Lumina, Krea, Sana, Wan, Hunyuan Video, LTXV, CogVideoX,
and related image/video families.

MrFlow pipeline:

1. Sample a low-resolution composition with a normal `KSampler`.
2. Decode and upscale in pixel space with an upscale model.
3. Re-encode the upscaled image with the VAE.
4. Refine briefly at target resolution with explicit model-space sigmas.

Method credit: [MrFlow](https://github.com/Xingyu-Zheng/MrFlow) by Xingyu-Zheng et al.
(arXiv:2607.01642). Structure and ComfyUI porting patterns are based on
[RealRebelAI's ComfyUI-Rebels-MrFlow](https://github.com/RealRebelAI/Rebels_MrFlow).
Licensed Apache-2.0, matching upstream.

## Status

- Verified: node registration and preset execution against ComfyUI source; sigma
  construction unit- and integration-tested against `comfy.samplers` (KSampler
  denoise-truncation parity for eps models, direct-sigma path for flow models);
  all workflow JSONs parse with checked link wiring.
- NOT yet verified: actual image/video generation quality. Flux 2, Z-Image Turbo,
  and Krea-2 preset numbers come from upstream references; all other presets are
  reasoned starting points — treat them as tuning baselines and report back what
  works.

## Install

```bash
git clone https://github.com/xk44/comfyui-mrflow-multi
ln -s "$(pwd)/comfyui-mrflow-multi/ComfyUI-MrFlow-Multi" /path/to/ComfyUI/custom_nodes/
```

(or copy the `ComfyUI-MrFlow-Multi` folder into `custom_nodes/`). Restart ComfyUI.

Requirements:

- A recent ComfyUI. No Python dependencies beyond what ComfyUI already ships.
- An SR model, e.g. `RealESRGAN_x2plus.pth` in `ComfyUI/models/upscale_models/`
  (any `UPSCALE_MODEL` loader output works).

Load a starter graph from `workflows/` and swap in your installed checkpoint, text
encoder, VAE, and upscale model filenames.

## Nodes

- `MrFlowMultiUpscaleEncode`: image + VAE + upscale model to upscaled image and prepared latent.
- `MrFlowVideoUpscaleEncode`: video frame batch + VAE + upscale model to upscaled frames and one temporally encoded latent batch.
- `MrFlowMultiRefine`: family-aware refine pass with `sigma_mode`.
- `MrFlowSigmas`: exports the refine schedule as `SIGMAS` for external sampler stacks.
- `MrFlowSDXLPreset`
- `MrFlowIllustriousPreset`
- `MrFlowPonyPreset`
- `MrFlowFlux1Preset`
- `MrFlowFlux2Preset`
- `MrFlowAnimaPreset`
- `MrFlowZITPreset`
- `MrFlowPonyV7Preset`
- `MrFlowChromaPreset`
- `MrFlowSD35Preset`
- `MrFlowHiDreamPreset`
- `MrFlowLumina2Preset`
- `MrFlowKrea2Preset`
- `MrFlowSanaPreset`
- `MrFlowNoobAIPreset`
- `MrFlowKolorsPreset`
- `MrFlowPixArtSigmaPreset`
- `MrFlowSD15Preset`
- `MrFlowWanPreset`
- `MrFlowHunyuanVideoPreset`
- `MrFlowLTXVPreset`
- `MrFlowCogVideoXPreset`

## Sigma Modes

`MrFlowMultiRefine` supports:

- `auto`: flow models use `direct_linear`; SDXL/eps models use `scheduler`.
- `direct_linear`: upstream direct sigma ramp from denoise to zero. Flow models only.
- `direct_shifted`: Rebels flowmatch-shifted direct sigma ramp. Flow models only.
- `scheduler`: ComfyUI scheduler path matching `KSampler` denoise truncation semantics.

Use `scheduler` with `normal` for SDXL, Illustrious, and Pony. Avoid `karras` on the
refine pass: with 1–3 refine steps, karras truncation starts at a near-zero sigma
(≈0.06 at denoise 0.15) and the refine becomes a no-op; `normal` starts at ≈0.5,
matching the intended refine strength. (Karras remains fine for the stage-1 KSampler.)
Flow-family workflows use
`euler` with simple/normal scheduling and usually keep CFG at 1.0 unless model guidance
is carried by conditioning, such as `FluxGuidance`.

## Third-party sampler packs (RES4LYF etc.)

Sampler/scheduler packs that register into ComfyUI's global registries work
automatically: the refine node's `sampler_name` and `scheduler` dropdowns are read
from `KSampler.SAMPLERS` / `SCHEDULERS`, and resolution goes through the same core
paths (`sampler_object`, `calculate_sigmas`). RES4LYF's `beta57` and `bong_tangent`
schedulers, for example, appear and work. The karras caveat above applies to any
bottom-weighted scheduler in `scheduler` sigma mode: check the start sigma with
`print_schedule` before trusting a 1–3 step refine.

Stage 1 is a plain sampler stage — replace the workflow `KSampler` with
`ClownsharKSampler`/`SharkSampler` or anything else freely.

To drive an external sampler stack (e.g. `SamplerCustom` or RES4LYF chains) with the
exact MrFlow refine schedule, use `MrFlowSigmas` (MODEL + steps/denoise/sigma_mode →
`SIGMAS` output) in place of `MrFlowMultiRefine`.

## Composing with other optimizations

Most inference optimizations are orthogonal to MrFlow and just work; two classes need
care:

**Step-caching (TeaCache, First-Block-Cache/Nunchaku FB-cache, EasyCache, wrapper
caches for Wan/Hunyuan):** these assume one monotone denoise trajectory. MrFlow runs
TWO trajectories (stage-1 low-res, then a 1–3 step refine at a different resolution
and explicit sigmas). Apply caching to the **stage-1 model only** — a cache carried
into the refine is stale (wrong resolution, wrong sigma range) and produces artifacts;
on a 1-step refine it can't help anyway. If your caching node patches the MODEL,
route the patched model to stage 1 and the unpatched model to `MrFlowMultiRefine`.

**Distilled checkpoints / distill-LoRAs (Lightning, Hyper-SD, schnell, Turbo):**
compose well (the MrFlow paper's headline claim) but bring their own sampler/CFG/
scheduler contracts — e.g. SDXL-Lightning wants euler + sgm_uniform at cfg 1, and a
distill-LoRA changes the effective sigma landscape. Use the distilled family's rules
for stage 1 and keep the refine denoise low (≤0.15); dedicated distilled presets are
planned once tuned on real outputs.

Fully orthogonal (no interaction with MrFlow staging): attention kernels
(SageAttention, FlashAttention-3), quantization (comfy-core fp8/fp4 via
comfy_kitchen, GGUF, Nunchaku/SVDQuant — any loader that outputs a normal MODEL),
and CFG shaping (APG, CFG-Zero*, guidance intervals) — though CFG tricks belong on
stage 1; a 1–3 step refine has no interval to shape.

## Presets

Presets are starting points, not validated quality targets for every checkpoint.

| Family        | Presets                                                                                                                                                |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| SDXL          | `base_25plus2`: 0.15, 25 + 2, cfg 6.0; `base_30plus3`: 0.20, 30 + 3, cfg 6.0                                                                           |
| Illustrious   | `base_25plus2`: 0.15, 26 + 2, cfg 5.5; `base_30plus3`: 0.20, 26 + 3, cfg 5.5                                                                           |
| Pony          | `base_25plus2`: 0.15, 26 + 2, cfg 7.0; `base_30plus3`: 0.20, 26 + 3, cfg 7.0                                                                           |
| Flux 1        | `dev_12plus1`: 0.12, 12 + 1, cfg 1.0; `dev_20plus1`: 0.12, 20 + 1, cfg 1.0; `schnell_4plus1`: 0.11, 4 + 1, cfg 1.0                                     |
| Flux 2        | `base4b_12plus1`: 0.12, 12 + 1, cfg 4.0; `base9b_12plus1`: 0.12, 12 + 1, cfg 4.0; `4b_4plus1`: 0.25, 4 + 1, cfg 1.0; `9b_4plus1`: 0.25, 4 + 1, cfg 1.0 |
| Anima         | `base_16plus1`: 0.12, 16 + 1, cfg 4.0; `base_24plus1`: 0.15, 24 + 1, cfg 4.5                                                                           |
| Z-Image Turbo | `9plus1`: 0.11, 9 + 1, cfg 1.0; `9plus2`: 0.13, 9 + 2, cfg 1.0; `12plus1`: 0.11, 12 + 1, cfg 1.0                                                       |
| Pony V7       | `base_25plus1`: 0.12, 25 + 1, cfg 5.0; `base_30plus2`: 0.15, 30 + 2, cfg 5.0                                                                           |
| Chroma        | `base_26plus1`: 0.12, 26 + 1, cfg 4.0; `base_30plus1`: 0.15, 30 + 1, cfg 4.5                                                                           |
| SD3.5         | `medium_28plus1`: 0.12, 28 + 1, cfg 4.5; `large_28plus1`: 0.12, 28 + 1, cfg 4.0                                                                        |
| HiDream       | `full_28plus1`: 0.12, 28 + 1, cfg 5.0; `dev_16plus1`: 0.12, 16 + 1, cfg 1.0; `fast_8plus1`: 0.11, 8 + 1, cfg 1.0                                       |
| Lumina 2      | `base_24plus1`: 0.12, 24 + 1, cfg 4.0                                                                                                                  |
| Krea-2        | `base_12plus1`: 0.12, 12 + 1, cfg 4.0; `base_20plus1`: 0.15, 20 + 1, cfg 4.0; `turbo_8plus1`: 0.11, 8 + 1, cfg 1.0                                     |
| Sana          | `base_20plus1`: 0.12, 20 + 1, cfg 4.5                                                                                                                  |
| NoobAI        | `base_25plus2`: 0.15, 26 + 2, cfg 5.0; `base_30plus3`: 0.20, 26 + 3, cfg 5.0                                                                           |
| Kolors        | `base_25plus2`: 0.15, 25 + 2, cfg 5.0                                                                                                                  |
| PixArt Sigma  | `base_20plus2`: 0.15, 20 + 2, cfg 4.5                                                                                                                  |
| SD1.5         | `base_25plus2`: 0.15, 25 + 2, cfg 7.0                                                                                                                  |
| Wan           | `t2v_20plus1`: 0.12, 20 + 1, cfg 5.0, 81 frames; `t2v_28plus1`: 0.15, 28 + 1, cfg 5.0, 81 frames                                                       |
| Hunyuan Video | `base_20plus1`: 0.12, 20 + 1, cfg 1.0, 73 frames                                                                                                       |
| LTXV          | `base_20plus1`: 0.12, 20 + 1, cfg 3.0, 97 frames                                                                                                       |
| CogVideoX     | `base_30plus2`: 0.15, 30 + 2, cfg 6.0, 49 frames                                                                                                       |

Flux 2 and Z-Image Turbo numbers are copied from the local upstream examples and Rebels
reference specified in `DESIGN.md`. SDXL, Illustrious, Pony, Flux 1, and Anima are
starting points from `DESIGN.md`; validate them against your target checkpoint.
Krea-2 numbers are copied from `RebelsMrFlowKrea2Preset`. Other Phase 2 image and
video numbers are unverified starting points from `DESIGN-PHASE2.md`.

Sana is experimental: its 32x DC-AE latent SR to re-encode roundtrip is unproven.

## Video

`MrFlowVideoUpscaleEncode` treats ComfyUI video as an `IMAGE` frame batch
`[T,H,W,C]`. It runs the SR model in chunks controlled by `sr_chunk_frames`, then
encodes all upscaled frames in one temporal VAE call with `vae.encode(upscaled)`.
When VRAM is tight, enable `tiled_encode` to call
`vae.encode_tiled(upscaled, tile_x=tile_size, tile_y=tile_size)`.

Per-frame SR flicker can happen before refine; the intended high-resolution refine
pass is expected to re-cohere it, but this is unverified.

## Workflows

The `workflows/` folder contains one 2x workflow per image family, plus Wan and LTXV
video workflow starters. Hunyuan Video and CogVideoX have preset nodes but no bundled
workflow; adapt the Wan/LTXV graph for those families. Replace placeholder model, text
encoder, VAE, and upscale model filenames with installed files in your ComfyUI setup.

Flux-family workflows include `FluxGuidance`. SDXL-family workflows use `KSampler`
with `dpmpp_2m` and `karras` for stage 1, and `normal` on the refine node.
