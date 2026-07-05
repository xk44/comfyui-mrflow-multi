# ComfyUI-MrFlow-Multi

ComfyUI custom nodes for MrFlow staged sampling across SDXL, Illustrious, Pony,
Flux 1, Flux 2, Anima, and Z-Image Turbo.

MrFlow pipeline:

1. Sample a low-resolution composition with a normal `KSampler`.
2. Decode and upscale in pixel space with an upscale model.
3. Re-encode the upscaled image with the VAE.
4. Refine briefly at target resolution with explicit model-space sigmas.

Method credit: MrFlow by Xingyu-Zheng et al. Structure and ComfyUI porting
patterns are based on RealRebelAI's ComfyUI-Rebels-MrFlow.

## Nodes

- `MrFlowMultiUpscaleEncode`: image + VAE + upscale model to upscaled image and prepared latent.
- `MrFlowMultiRefine`: family-aware refine pass with `sigma_mode`.
- `MrFlowSDXLPreset`
- `MrFlowIllustriousPreset`
- `MrFlowPonyPreset`
- `MrFlowFlux1Preset`
- `MrFlowFlux2Preset`
- `MrFlowAnimaPreset`
- `MrFlowZITPreset`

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

## Presets

Presets are starting points, not validated quality targets for every checkpoint.

| Family        | Presets                                                                                                                                                |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| SDXL          | `base_25plus2`: 0.15, 25 + 2, cfg 6.0; `base_30plus3`: 0.20, 30 + 3, cfg 6.0                                                                           |
| Illustrious   | `base_25plus2`: 0.15, 26 + 2, cfg 5.5; `base_30plus3`: 0.20, 26 + 3, cfg 5.5                                                                           |
| Pony          | `base_25plus2`: 0.15, 26 + 2, cfg 7.0; `base_30plus3`: 0.20, 26 + 3, cfg 7.0                                                                           |
| Flux 1        | `dev_12plus1`: 0.12, 12 + 1, cfg 1.0; `dev_20plus1`: 0.15, 20 + 1, cfg 1.0; `schnell_4plus1`: 0.11, 4 + 1, cfg 1.0                                     |
| Flux 2        | `base4b_12plus1`: 0.12, 12 + 1, cfg 4.0; `base9b_12plus1`: 0.12, 12 + 1, cfg 4.0; `4b_4plus1`: 0.25, 4 + 1, cfg 1.0; `9b_4plus1`: 0.25, 4 + 1, cfg 1.0 |
| Anima         | `base_16plus1`: 0.12, 16 + 1, cfg 4.0; `base_24plus1`: 0.15, 24 + 1, cfg 4.5                                                                           |
| Z-Image Turbo | `9plus1`: 0.11, 9 + 1, cfg 1.0; `9plus2`: 0.13, 9 + 2, cfg 1.0; `12plus1`: 0.11, 12 + 1, cfg 1.0                                                       |

Flux 2 and Z-Image Turbo numbers are copied from the local upstream examples and Rebels
reference specified in `DESIGN.md`. SDXL, Illustrious, Pony, Flux 1, and Anima are
starting points from `DESIGN.md`; validate them against your target checkpoint.

## Workflows

The `workflows/` folder contains one 2x workflow per family. Replace placeholder model,
text encoder, VAE, and upscale model filenames with installed files in your ComfyUI setup.

Flux-family workflows include `FluxGuidance`. SDXL-family workflows use `KSampler`
with `dpmpp_2m` and `karras` for stage 1, and `normal` on the refine node.
