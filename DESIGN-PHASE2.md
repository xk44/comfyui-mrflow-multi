# Phase 2 — All remaining image + video families

Extends the shipped pack (see DESIGN.md — its rules still apply: same node file, same
preset base class, same refine node untouched, sigma math module untouched). Phase 2 adds
PRESET NODES + WORKFLOWS only, plus ONE new node for video. All new preset numbers are
starting points — mark unverified in README.

## New image preset nodes (all reuse MrFlowMultiPresetBase)

Flow-matching (refine auto → direct_linear):

| Node class            | Presets {denoise, stage1, refine, cfg}                                                                 | Notes                                                                                                 |
| --------------------- | ------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| `MrFlowPonyV7Preset`  | `base_25plus1` {0.12, 25, 1, 5.0}, `base_30plus2` {0.15, 30, 2, 5.0}                                   | AuraFlow arch                                                                                         |
| `MrFlowChromaPreset`  | `base_26plus1` {0.12, 26, 1, 4.0}, `base_30plus1` {0.15, 30, 1, 4.5}                                   | un-distilled Flux Schnell fork — real CFG works                                                       |
| `MrFlowSD35Preset`    | `medium_28plus1` {0.12, 28, 1, 4.5}, `large_28plus1` {0.12, 28, 1, 4.0}                                |                                                                                                       |
| `MrFlowHiDreamPreset` | `full_28plus1` {0.12, 28, 1, 5.0}, `dev_16plus1` {0.12, 16, 1, 1.0}, `fast_8plus1` {0.11, 8, 1, 1.0}   | dev/fast are distilled → cfg 1                                                                        |
| `MrFlowLumina2Preset` | `base_24plus1` {0.12, 24, 1, 4.0}                                                                      |                                                                                                       |
| `MrFlowKrea2Preset`   | `base_12plus1` {0.12, 12, 1, 4.0}, `base_20plus1` {0.15, 20, 1, 4.0}, `turbo_8plus1` {0.11, 8, 1, 1.0} | copy Rebels VERBATIM                                                                                  |
| `MrFlowSanaPreset`    | `base_20plus1` {0.12, 20, 1, 4.5}                                                                      | EXPERIMENTAL: 32x DC-AE latent; SR→re-encode roundtrip unproven — say so in README + node description |

Eps/v-pred (refine auto → scheduler; v-pred still ModelSamplingDiscrete, sigma_max ~14.6, works):

| Node class                | Presets                                                           | Notes                                                                |
| ------------------------- | ----------------------------------------------------------------- | -------------------------------------------------------------------- |
| `MrFlowNoobAIPreset`      | same shapes as Illustrious, cfg 5.0                               | Illustrious derivative; eps AND v-pred checkpoints exist — both fine |
| `MrFlowKolorsPreset`      | `base_25plus2` {0.15, 25, 2, 5.0}                                 | SDXL-like, ChatGLM TE                                                |
| `MrFlowPixArtSigmaPreset` | `base_20plus2` {0.15, 20, 2, 4.5}                                 |                                                                      |
| `MrFlowSD15Preset`        | `base_25plus2` {0.15, 25, 2, 7.0}, DEFAULT_TARGET 1024 (512→1024) | low value, included for completeness                                 |

## New video preset nodes

Same base class + one extra required input `frames` ("INT", default per family) appended
to INPUT_TYPES via override, and an extra INT return `frames` (append to RETURN_TYPES —
keep existing 8 outputs in the same order, frames is 9th).

| Node class                 | Presets                                                            | frames default | Notes                     |
| -------------------------- | ------------------------------------------------------------------ | -------------- | ------------------------- |
| `MrFlowWanPreset`          | `t2v_20plus1` {0.12, 20, 1, 5.0}, `t2v_28plus1` {0.15, 28, 1, 5.0} | 81             | Wan 2.1/2.2, flow         |
| `MrFlowHunyuanVideoPreset` | `base_20plus1` {0.12, 20, 1, 1.0}                                  | 73             | embedded guidance → cfg 1 |
| `MrFlowLTXVPreset`         | `base_20plus1` {0.12, 20, 1, 3.0}                                  | 97             |                           |
| `MrFlowCogVideoXPreset`    | `base_30plus2` {0.15, 30, 2, 6.0}                                  | 49             | v-pred → scheduler path   |

## New node: MrFlowVideoUpscaleEncode

Video variant of MrFlowMultiUpscaleEncode. Video in Comfy flows as IMAGE = [T,H,W,C]
frame batch; video VAEs encode the whole batch temporally — the existing per-image
encode loop would DESTROY temporal compression, hence a separate node.

Inputs: image, vae, upscale_model, target_width, target_height, resize_method,
`sr_chunk_frames` ("INT", default 8, min 1 — frames per SR forward pass, VRAM bound),
`tiled_encode` ("BOOLEAN", default False), `tile_size` ("INT", default 512, step 64).

Behavior:

- SR frames in chunks of sr_chunk_frames via the same `_run_upscale_model` shim,
  `torch.cat` results (pure helper `iter_frame_chunks(total, chunk) -> list[(start, end)]`
  goes in `mrflow_multi_sigmas.py`… no — put it in a new pure module
  `mrflow_multi_video.py`, importable with torch only, and unit-test it).
- Resize to target if needed (same as image node).
- Encode ALL frames in ONE call: `vae.encode(upscaled)` — never per-frame.
  If tiled_encode: `vae.encode_tiled(upscaled, tile_x=tile_size, tile_y=tile_size)`
  (signature verified at comfy/sd.py:1187; do not pass tile_t unless exposing it).
- Return (upscaled_image, {"samples": latent}).

The existing MrFlowMultiRefine already handles 5D latents (decode reshape) — do not touch it.

## Workflows

One `<family>_2x_mrflow.json` per new image family (copy the closest existing phase-1
workflow: flow families copy flux1/anima graph, eps families copy sdxl graph — remember
refine scheduler widget must be "normal", never "karras").
Video workflows for wan + ltxv only (hunyuan/cogvideox users can adapt; note in README):
copy a flow graph, swap in `MrFlowVideoUpscaleEncode`, EmptyHunyuanLatentVideo-style
latent node per family if available in core (check comfy_extras; if the exact empty-video
latent node name is uncertain, use the one found in comfyui-ref source — verify against
NODE_CLASS_MAPPINGS in the checkout, do not guess names).
Loader placeholders: UNETLoader + CLIPLoader/DualCLIPLoader + VAELoader as appropriate.

## Tests

Extend tests/ with `test_video.py` (pure, torch-only): iter_frame_chunks covers exact
division, remainder, chunk > total, chunk=1; error on chunk<=0 or total<=0.
Command: `uv run --with torch --with pytest python -m pytest tests/ -q` — must pass.

## README

Add the new families to the preset table, a Video section (chunked SR, single-call
temporal VAE encode, tiled_encode for VRAM, flicker caveat: per-frame SR flicker is
expected to be re-cohered by the high-res refine pass — unverified), and mark Sana
experimental.
