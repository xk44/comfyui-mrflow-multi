from __future__ import annotations

import torch

import comfy.sample
import comfy.samplers
import comfy.utils
import folder_paths  # noqa: F401

try:
    import latent_preview
except Exception:  # pragma: no cover
    latent_preview = None

from nodes import MAX_RESOLUTION

try:
    from .mrflow_multi_sigmas import (
        direct_sigmas_for_sigma_max,
        model_sigma_max,
        resolve_sigma_mode,
        scheduler_step_count,
        truncate_for_denoise,
    )
    from .mrflow_multi_video import iter_frame_chunks
except ImportError:  # pragma: no cover
    from mrflow_multi_sigmas import (
        direct_sigmas_for_sigma_max,
        model_sigma_max,
        resolve_sigma_mode,
        scheduler_step_count,
        truncate_for_denoise,
    )
    from mrflow_multi_video import iter_frame_chunks


# ComfyUI-MrFlow-Multi
# MrFlow staged sampling (training-free acceleration) for SDXL, Illustrious,
# Pony, Flux 1, Flux 2, Anima, and Z-Image Turbo.
#
# Method credit: MrFlow — Xingyu-Zheng et al.
# Port structure credit: RealRebelAI's ComfyUI-Rebels-MrFlow.


def _resize_image(image: torch.Tensor, width: int, height: int, method: str = "bicubic") -> torch.Tensor:
    samples = image.movedim(-1, 1)
    resized = comfy.utils.common_upscale(samples, width, height, method, "disabled")
    return resized.movedim(1, -1)


def _run_upscale_model(upscale_model, image):
    from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel

    if hasattr(ImageUpscaleWithModel, "execute"):
        try:
            return ImageUpscaleWithModel.execute(upscale_model, image)[0]
        except TypeError:
            return ImageUpscaleWithModel().execute(upscale_model, image)[0]
    return ImageUpscaleWithModel().upscale(upscale_model, image)[0]


def _fix_latent_channels(model, latent_samples, latent_dict):
    try:
        return comfy.sample.fix_empty_latent_channels(
            model,
            latent_samples,
            latent_dict.get("downscale_ratio_spacial", None),
            latent_dict.get("downscale_ratio_temporal", None),
        )
    except TypeError:
        return comfy.sample.fix_empty_latent_channels(model, latent_samples)


def _round16(value: float) -> int:
    return max(16, int(round(float(value) / 16.0)) * 16)


class MrFlowMultiPresetBase:
    PRESETS: dict[str, dict[str, float | int]] = {}
    DEFAULT_PRESET: str = ""
    DEFAULT_TARGET_WIDTH = 1024
    DEFAULT_TARGET_HEIGHT = 1024
    CATEGORY = "MrFlow/Multi"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target_width": (
                    "INT",
                    {
                        "default": cls.DEFAULT_TARGET_WIDTH,
                        "min": 64,
                        "max": MAX_RESOLUTION,
                        "step": 16,
                    },
                ),
                "target_height": (
                    "INT",
                    {
                        "default": cls.DEFAULT_TARGET_HEIGHT,
                        "min": 64,
                        "max": MAX_RESOLUTION,
                        "step": 16,
                    },
                ),
                "preset": (list(cls.PRESETS.keys()), {"default": cls.DEFAULT_PRESET}),
                "upscale_factor": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 8.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "FLOAT", "INT", "INT", "FLOAT")
    RETURN_NAMES = (
        "low_width",
        "low_height",
        "target_width",
        "target_height",
        "refine_denoise",
        "stage1_steps",
        "refine_steps",
        "cfg",
    )
    FUNCTION = "build"

    def build(self, target_width: int, target_height: int, preset: str, upscale_factor: float):
        preset_cfg = self.PRESETS[preset]
        return (
            _round16(target_width / upscale_factor),
            _round16(target_height / upscale_factor),
            int(target_width),
            int(target_height),
            float(preset_cfg["denoise"]),
            int(preset_cfg["stage1_steps"]),
            int(preset_cfg["refine_steps"]),
            float(preset_cfg["cfg"]),
        )


class MrFlowSDXLPreset(MrFlowMultiPresetBase):
    PRESETS = {
        "base_25plus2": {"denoise": 0.15, "stage1_steps": 25, "refine_steps": 2, "cfg": 6.0},
        "base_30plus3": {"denoise": 0.20, "stage1_steps": 30, "refine_steps": 3, "cfg": 6.0},
    }
    DEFAULT_PRESET = "base_25plus2"
    DEFAULT_TARGET_WIDTH = 2048
    DEFAULT_TARGET_HEIGHT = 2048
    CATEGORY = "MrFlow/Multi/SDXL"


class MrFlowIllustriousPreset(MrFlowMultiPresetBase):
    PRESETS = {
        "base_25plus2": {"denoise": 0.15, "stage1_steps": 26, "refine_steps": 2, "cfg": 5.5},
        "base_30plus3": {"denoise": 0.20, "stage1_steps": 26, "refine_steps": 3, "cfg": 5.5},
    }
    DEFAULT_PRESET = "base_25plus2"
    DEFAULT_TARGET_WIDTH = 2048
    DEFAULT_TARGET_HEIGHT = 2048
    CATEGORY = "MrFlow/Multi/Illustrious"


class MrFlowPonyPreset(MrFlowMultiPresetBase):
    PRESETS = {
        "base_25plus2": {"denoise": 0.15, "stage1_steps": 26, "refine_steps": 2, "cfg": 7.0},
        "base_30plus3": {"denoise": 0.20, "stage1_steps": 26, "refine_steps": 3, "cfg": 7.0},
    }
    DEFAULT_PRESET = "base_25plus2"
    DEFAULT_TARGET_WIDTH = 2048
    DEFAULT_TARGET_HEIGHT = 2048
    CATEGORY = "MrFlow/Multi/Pony"


class MrFlowFlux1Preset(MrFlowMultiPresetBase):
    PRESETS = {
        "dev_12plus1": {"denoise": 0.12, "stage1_steps": 12, "refine_steps": 1, "cfg": 1.0},
        "dev_20plus1": {"denoise": 0.12, "stage1_steps": 20, "refine_steps": 1, "cfg": 1.0},
        "schnell_4plus1": {"denoise": 0.11, "stage1_steps": 4, "refine_steps": 1, "cfg": 1.0},
    }
    DEFAULT_PRESET = "dev_12plus1"
    CATEGORY = "MrFlow/Multi/Flux 1"


class MrFlowFlux2Preset(MrFlowMultiPresetBase):
    PRESETS = {
        "base4b_12plus1": {"denoise": 0.12, "stage1_steps": 12, "refine_steps": 1, "cfg": 4.0},
        "base9b_12plus1": {"denoise": 0.12, "stage1_steps": 12, "refine_steps": 1, "cfg": 4.0},
        "4b_4plus1": {"denoise": 0.25, "stage1_steps": 4, "refine_steps": 1, "cfg": 1.0},
        "9b_4plus1": {"denoise": 0.25, "stage1_steps": 4, "refine_steps": 1, "cfg": 1.0},
    }
    DEFAULT_PRESET = "base9b_12plus1"
    CATEGORY = "MrFlow/Multi/Flux 2"


class MrFlowAnimaPreset(MrFlowMultiPresetBase):
    PRESETS = {
        "base_16plus1": {"denoise": 0.12, "stage1_steps": 16, "refine_steps": 1, "cfg": 4.0},
        "base_24plus1": {"denoise": 0.15, "stage1_steps": 24, "refine_steps": 1, "cfg": 4.5},
    }
    DEFAULT_PRESET = "base_16plus1"
    CATEGORY = "MrFlow/Multi/Anima"


class MrFlowZITPreset(MrFlowMultiPresetBase):
    PRESETS = {
        "9plus1": {"denoise": 0.11, "stage1_steps": 9, "refine_steps": 1, "cfg": 1.0},
        "9plus2": {"denoise": 0.13, "stage1_steps": 9, "refine_steps": 2, "cfg": 1.0},
        "12plus1": {"denoise": 0.11, "stage1_steps": 12, "refine_steps": 1, "cfg": 1.0},
    }
    DEFAULT_PRESET = "9plus1"
    CATEGORY = "MrFlow/Multi/Z-Image Turbo"


class MrFlowPonyV7Preset(MrFlowMultiPresetBase):
    PRESETS = {
        "base_25plus1": {"denoise": 0.12, "stage1_steps": 25, "refine_steps": 1, "cfg": 5.0},
        "base_30plus2": {"denoise": 0.15, "stage1_steps": 30, "refine_steps": 2, "cfg": 5.0},
    }
    DEFAULT_PRESET = "base_25plus1"
    CATEGORY = "MrFlow/Multi/Pony V7"


class MrFlowChromaPreset(MrFlowMultiPresetBase):
    PRESETS = {
        "base_26plus1": {"denoise": 0.12, "stage1_steps": 26, "refine_steps": 1, "cfg": 4.0},
        "base_30plus1": {"denoise": 0.15, "stage1_steps": 30, "refine_steps": 1, "cfg": 4.5},
    }
    DEFAULT_PRESET = "base_26plus1"
    CATEGORY = "MrFlow/Multi/Chroma"


class MrFlowSD35Preset(MrFlowMultiPresetBase):
    PRESETS = {
        "medium_28plus1": {"denoise": 0.12, "stage1_steps": 28, "refine_steps": 1, "cfg": 4.5},
        "large_28plus1": {"denoise": 0.12, "stage1_steps": 28, "refine_steps": 1, "cfg": 4.0},
    }
    DEFAULT_PRESET = "medium_28plus1"
    CATEGORY = "MrFlow/Multi/SD3.5"


class MrFlowHiDreamPreset(MrFlowMultiPresetBase):
    PRESETS = {
        "full_28plus1": {"denoise": 0.12, "stage1_steps": 28, "refine_steps": 1, "cfg": 5.0},
        "dev_16plus1": {"denoise": 0.12, "stage1_steps": 16, "refine_steps": 1, "cfg": 1.0},
        "fast_8plus1": {"denoise": 0.11, "stage1_steps": 8, "refine_steps": 1, "cfg": 1.0},
    }
    DEFAULT_PRESET = "full_28plus1"
    CATEGORY = "MrFlow/Multi/HiDream"


class MrFlowLumina2Preset(MrFlowMultiPresetBase):
    PRESETS = {
        "base_24plus1": {"denoise": 0.12, "stage1_steps": 24, "refine_steps": 1, "cfg": 4.0},
    }
    DEFAULT_PRESET = "base_24plus1"
    CATEGORY = "MrFlow/Multi/Lumina 2"


class MrFlowKrea2Preset(MrFlowMultiPresetBase):
    PRESETS = {
        "base_12plus1": {"denoise": 0.12, "stage1_steps": 12, "refine_steps": 1, "cfg": 4.0},
        "base_20plus1": {"denoise": 0.15, "stage1_steps": 20, "refine_steps": 1, "cfg": 4.0},
        "turbo_8plus1": {"denoise": 0.11, "stage1_steps": 8, "refine_steps": 1, "cfg": 1.0},
    }
    DEFAULT_PRESET = "base_12plus1"
    CATEGORY = "MrFlow/Multi/Krea-2"


class MrFlowSanaPreset(MrFlowMultiPresetBase):
    DESCRIPTION = "EXPERIMENTAL: Sana 32x DC-AE latent SR to re-encode roundtrip is unproven."
    PRESETS = {
        "base_20plus1": {"denoise": 0.12, "stage1_steps": 20, "refine_steps": 1, "cfg": 4.5},
    }
    DEFAULT_PRESET = "base_20plus1"
    CATEGORY = "MrFlow/Multi/Sana"


class MrFlowNoobAIPreset(MrFlowMultiPresetBase):
    PRESETS = {
        "base_25plus2": {"denoise": 0.15, "stage1_steps": 26, "refine_steps": 2, "cfg": 5.0},
        "base_30plus3": {"denoise": 0.20, "stage1_steps": 26, "refine_steps": 3, "cfg": 5.0},
    }
    DEFAULT_PRESET = "base_25plus2"
    DEFAULT_TARGET_WIDTH = 2048
    DEFAULT_TARGET_HEIGHT = 2048
    CATEGORY = "MrFlow/Multi/NoobAI"


class MrFlowKolorsPreset(MrFlowMultiPresetBase):
    PRESETS = {
        "base_25plus2": {"denoise": 0.15, "stage1_steps": 25, "refine_steps": 2, "cfg": 5.0},
    }
    DEFAULT_PRESET = "base_25plus2"
    DEFAULT_TARGET_WIDTH = 2048
    DEFAULT_TARGET_HEIGHT = 2048
    CATEGORY = "MrFlow/Multi/Kolors"


class MrFlowPixArtSigmaPreset(MrFlowMultiPresetBase):
    PRESETS = {
        "base_20plus2": {"denoise": 0.15, "stage1_steps": 20, "refine_steps": 2, "cfg": 4.5},
    }
    DEFAULT_PRESET = "base_20plus2"
    CATEGORY = "MrFlow/Multi/PixArt Sigma"


class MrFlowSD15Preset(MrFlowMultiPresetBase):
    PRESETS = {
        "base_25plus2": {"denoise": 0.15, "stage1_steps": 25, "refine_steps": 2, "cfg": 7.0},
    }
    DEFAULT_PRESET = "base_25plus2"
    DEFAULT_TARGET_WIDTH = 1024
    DEFAULT_TARGET_HEIGHT = 1024
    CATEGORY = "MrFlow/Multi/SD1.5"


class MrFlowVideoPresetBase(MrFlowMultiPresetBase):
    DEFAULT_FRAMES = 81

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["required"] = dict(inputs["required"])
        inputs["required"]["frames"] = ("INT", {"default": cls.DEFAULT_FRAMES, "min": 1, "max": MAX_RESOLUTION, "step": 1})
        return inputs

    RETURN_TYPES = MrFlowMultiPresetBase.RETURN_TYPES + ("INT",)
    RETURN_NAMES = MrFlowMultiPresetBase.RETURN_NAMES + ("frames",)

    def build(self, target_width: int, target_height: int, preset: str, upscale_factor: float, frames: int):
        return super().build(target_width, target_height, preset, upscale_factor) + (int(frames),)


class MrFlowWanPreset(MrFlowVideoPresetBase):
    PRESETS = {
        "t2v_20plus1": {"denoise": 0.12, "stage1_steps": 20, "refine_steps": 1, "cfg": 5.0},
        "t2v_28plus1": {"denoise": 0.15, "stage1_steps": 28, "refine_steps": 1, "cfg": 5.0},
    }
    DEFAULT_PRESET = "t2v_20plus1"
    DEFAULT_TARGET_WIDTH = 832
    DEFAULT_TARGET_HEIGHT = 480
    DEFAULT_FRAMES = 81
    CATEGORY = "MrFlow/Multi/Wan"


class MrFlowHunyuanVideoPreset(MrFlowVideoPresetBase):
    PRESETS = {
        "base_20plus1": {"denoise": 0.12, "stage1_steps": 20, "refine_steps": 1, "cfg": 1.0},
    }
    DEFAULT_PRESET = "base_20plus1"
    DEFAULT_TARGET_WIDTH = 848
    DEFAULT_TARGET_HEIGHT = 480
    DEFAULT_FRAMES = 73
    CATEGORY = "MrFlow/Multi/Hunyuan Video"


class MrFlowLTXVPreset(MrFlowVideoPresetBase):
    PRESETS = {
        "base_20plus1": {"denoise": 0.12, "stage1_steps": 20, "refine_steps": 1, "cfg": 3.0},
    }
    DEFAULT_PRESET = "base_20plus1"
    DEFAULT_TARGET_WIDTH = 768
    DEFAULT_TARGET_HEIGHT = 512
    DEFAULT_FRAMES = 97
    CATEGORY = "MrFlow/Multi/LTXV"


class MrFlowCogVideoXPreset(MrFlowVideoPresetBase):
    PRESETS = {
        "base_30plus2": {"denoise": 0.15, "stage1_steps": 30, "refine_steps": 2, "cfg": 6.0},
    }
    DEFAULT_PRESET = "base_30plus2"
    DEFAULT_FRAMES = 49
    CATEGORY = "MrFlow/Multi/CogVideoX"


class MrFlowMultiUpscaleEncode:
    CATEGORY = "MrFlow/Multi"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "vae": ("VAE",),
                "upscale_model": ("UPSCALE_MODEL",),
                "target_width": ("INT", {"default": 1024, "min": 64, "max": MAX_RESOLUTION, "step": 16}),
                "target_height": ("INT", {"default": 1024, "min": 64, "max": MAX_RESOLUTION, "step": 16}),
                "resize_method": (["bicubic", "bilinear", "area", "nearest-exact"], {"default": "bicubic"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "LATENT")
    RETURN_NAMES = ("upscaled_image", "prepared_latent")
    FUNCTION = "prepare"

    def prepare(self, image, vae, upscale_model, target_width: int, target_height: int, resize_method: str):
        upscaled = _run_upscale_model(upscale_model, image)
        if upscaled.shape[2] != target_width or upscaled.shape[1] != target_height:
            upscaled = _resize_image(upscaled, target_width, target_height, method=resize_method)

        if upscaled.shape[0] > 1:
            latent_batches = []
            for i in range(upscaled.shape[0]):
                latent_batches.append(vae.encode(upscaled[i : i + 1]))
            encoded_latent = torch.cat(latent_batches, dim=0)
        else:
            encoded_latent = vae.encode(upscaled)
        return (upscaled, {"samples": encoded_latent})


class MrFlowVideoUpscaleEncode:
    CATEGORY = "MrFlow/Multi"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "vae": ("VAE",),
                "upscale_model": ("UPSCALE_MODEL",),
                "target_width": ("INT", {"default": 1024, "min": 64, "max": MAX_RESOLUTION, "step": 16}),
                "target_height": ("INT", {"default": 1024, "min": 64, "max": MAX_RESOLUTION, "step": 16}),
                "resize_method": (["bicubic", "bilinear", "area", "nearest-exact"], {"default": "bicubic"}),
                "sr_chunk_frames": ("INT", {"default": 8, "min": 1, "max": MAX_RESOLUTION}),
                "tiled_encode": ("BOOLEAN", {"default": False}),
                "tile_size": ("INT", {"default": 512, "min": 64, "max": MAX_RESOLUTION, "step": 64}),
            }
        }

    RETURN_TYPES = ("IMAGE", "LATENT")
    RETURN_NAMES = ("upscaled_image", "prepared_latent")
    FUNCTION = "prepare"

    def prepare(
        self,
        image,
        vae,
        upscale_model,
        target_width: int,
        target_height: int,
        resize_method: str,
        sr_chunk_frames: int,
        tiled_encode: bool,
        tile_size: int,
    ):
        upscaled_chunks = []
        for start, end in iter_frame_chunks(int(image.shape[0]), int(sr_chunk_frames)):
            upscaled_chunks.append(_run_upscale_model(upscale_model, image[start:end]))
        upscaled = torch.cat(upscaled_chunks, dim=0)

        if upscaled.shape[2] != target_width or upscaled.shape[1] != target_height:
            upscaled = _resize_image(upscaled, target_width, target_height, method=resize_method)

        if tiled_encode:
            encoded_latent = vae.encode_tiled(upscaled, tile_x=int(tile_size), tile_y=int(tile_size))
        else:
            encoded_latent = vae.encode(upscaled)
        return (upscaled, {"samples": encoded_latent})


def build_refine_sigmas(model, steps: int, denoise: float, sigma_mode: str, scheduler: str):
    model_sampling = model.get_model_object("model_sampling")
    sigma_max = model_sigma_max(model_sampling)
    resolved_mode = resolve_sigma_mode(sigma_mode, sigma_max)
    device = model.load_device

    if resolved_mode == "scheduler":
        new_steps = scheduler_step_count(steps, denoise)
        full_sigmas = comfy.samplers.calculate_sigmas(model_sampling, scheduler, new_steps)
        sigmas = truncate_for_denoise(full_sigmas, steps).to(device)
    else:
        sigmas = direct_sigmas_for_sigma_max(denoise, steps, resolved_mode, sigma_max, device=device)

    return sigmas, resolved_mode, sigma_max


class MrFlowSigmas:
    """Export the MrFlow refine sigma schedule as SIGMAS.

    For driving external sampler stacks (SamplerCustom, RES4LYF ClownsharKSampler
    chains, etc.) with the exact schedule MrFlowMultiRefine would use.
    """

    CATEGORY = "MrFlow/Multi"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "steps": ("INT", {"default": 1, "min": 1, "max": 10000}),
                "denoise": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 1.0, "step": 0.01, "round": 0.001}),
                "sigma_mode": (
                    ["auto", "direct_linear", "direct_shifted", "scheduler"],
                    {"default": "auto"},
                ),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "normal"}),
            }
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "build"

    def build(self, model, steps, denoise, sigma_mode, scheduler):
        sigmas, _, _ = build_refine_sigmas(model, steps, denoise, sigma_mode, scheduler)
        return (sigmas,)


class MrFlowMultiRefine:
    CATEGORY = "MrFlow/Multi"
    DEFAULT_DENOISE = 0.12
    DEFAULT_STEPS = 1
    DEFAULT_CFG = 1.0
    DEFAULT_SIGMA_MODE = "auto"
    DEFAULT_SCHEDULER = "normal"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "seed": (
                    "INT",
                    {"default": 2026, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True},
                ),
                "steps": ("INT", {"default": cls.DEFAULT_STEPS, "min": 1, "max": 10000}),
                "cfg": ("FLOAT", {"default": cls.DEFAULT_CFG, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "denoise": ("FLOAT", {"default": cls.DEFAULT_DENOISE, "min": 0.0, "max": 1.0, "step": 0.01, "round": 0.001}),
                "sigma_mode": (
                    ["auto", "direct_linear", "direct_shifted", "scheduler"],
                    {"default": cls.DEFAULT_SIGMA_MODE},
                ),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": cls.DEFAULT_SCHEDULER}),
                "print_schedule": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("LATENT", "IMAGE")
    RETURN_NAMES = ("refined_latent", "refined_image")
    FUNCTION = "refine"

    def _build_sigmas(self, model, steps: int, denoise: float, sigma_mode: str, scheduler: str):
        return build_refine_sigmas(model, steps, denoise, sigma_mode, scheduler)

    def refine(
        self,
        model,
        vae,
        positive,
        negative,
        latent_image,
        seed,
        steps,
        cfg,
        sampler_name,
        denoise,
        sigma_mode,
        scheduler,
        print_schedule,
    ):
        latent = latent_image.copy()
        latent_samples = _fix_latent_channels(model, latent["samples"], latent)
        latent["samples"] = latent_samples

        noise = comfy.sample.prepare_noise(latent_samples, seed, latent.get("batch_index", None))
        noise_mask = latent.get("noise_mask", None)

        sigmas, resolved_mode, sigma_max = self._build_sigmas(model, steps, denoise, sigma_mode, scheduler)
        if print_schedule:
            print(
                f"[MrFlow Multi] refine sigmas "
                f"(mode={resolved_mode}, scheduler={scheduler}, sigma_max={sigma_max:.6g}): {sigmas.tolist()}"
            )

        sampler = comfy.samplers.sampler_object(sampler_name)
        callback = None
        if latent_preview is not None:
            try:
                callback = latent_preview.prepare_callback(model, sigmas.shape[-1] - 1)
            except Exception:
                callback = None
        disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

        refined_samples = comfy.sample.sample_custom(
            model,
            noise,
            cfg,
            sampler,
            sigmas,
            positive,
            negative,
            latent_samples,
            noise_mask=noise_mask,
            callback=callback,
            disable_pbar=disable_pbar,
            seed=seed,
        )

        refined_latent = latent.copy()
        refined_latent.pop("downscale_ratio_spacial", None)
        refined_latent.pop("downscale_ratio_temporal", None)
        refined_latent["samples"] = refined_samples

        refined_image = vae.decode(refined_samples)
        if len(refined_image.shape) == 5:
            refined_image = refined_image.reshape(
                -1,
                refined_image.shape[-3],
                refined_image.shape[-2],
                refined_image.shape[-1],
            )
        return (refined_latent, refined_image)


NODE_CLASS_MAPPINGS = {
    "MrFlowSDXLPreset": MrFlowSDXLPreset,
    "MrFlowIllustriousPreset": MrFlowIllustriousPreset,
    "MrFlowPonyPreset": MrFlowPonyPreset,
    "MrFlowFlux1Preset": MrFlowFlux1Preset,
    "MrFlowFlux2Preset": MrFlowFlux2Preset,
    "MrFlowAnimaPreset": MrFlowAnimaPreset,
    "MrFlowZITPreset": MrFlowZITPreset,
    "MrFlowPonyV7Preset": MrFlowPonyV7Preset,
    "MrFlowChromaPreset": MrFlowChromaPreset,
    "MrFlowSD35Preset": MrFlowSD35Preset,
    "MrFlowHiDreamPreset": MrFlowHiDreamPreset,
    "MrFlowLumina2Preset": MrFlowLumina2Preset,
    "MrFlowKrea2Preset": MrFlowKrea2Preset,
    "MrFlowSanaPreset": MrFlowSanaPreset,
    "MrFlowNoobAIPreset": MrFlowNoobAIPreset,
    "MrFlowKolorsPreset": MrFlowKolorsPreset,
    "MrFlowPixArtSigmaPreset": MrFlowPixArtSigmaPreset,
    "MrFlowSD15Preset": MrFlowSD15Preset,
    "MrFlowWanPreset": MrFlowWanPreset,
    "MrFlowHunyuanVideoPreset": MrFlowHunyuanVideoPreset,
    "MrFlowLTXVPreset": MrFlowLTXVPreset,
    "MrFlowCogVideoXPreset": MrFlowCogVideoXPreset,
    "MrFlowSigmas": MrFlowSigmas,
    "MrFlowMultiUpscaleEncode": MrFlowMultiUpscaleEncode,
    "MrFlowVideoUpscaleEncode": MrFlowVideoUpscaleEncode,
    "MrFlowMultiRefine": MrFlowMultiRefine,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MrFlowSDXLPreset": "SDXL MrFlow Preset",
    "MrFlowIllustriousPreset": "Illustrious MrFlow Preset",
    "MrFlowPonyPreset": "Pony MrFlow Preset",
    "MrFlowFlux1Preset": "Flux 1 MrFlow Preset",
    "MrFlowFlux2Preset": "Flux 2 MrFlow Preset",
    "MrFlowAnimaPreset": "Anima MrFlow Preset",
    "MrFlowZITPreset": "Z-Image Turbo MrFlow Preset",
    "MrFlowPonyV7Preset": "Pony V7 MrFlow Preset",
    "MrFlowChromaPreset": "Chroma MrFlow Preset",
    "MrFlowSD35Preset": "SD3.5 MrFlow Preset",
    "MrFlowHiDreamPreset": "HiDream MrFlow Preset",
    "MrFlowLumina2Preset": "Lumina 2 MrFlow Preset",
    "MrFlowKrea2Preset": "Krea-2 MrFlow Preset",
    "MrFlowSanaPreset": "Sana MrFlow Preset",
    "MrFlowNoobAIPreset": "NoobAI MrFlow Preset",
    "MrFlowKolorsPreset": "Kolors MrFlow Preset",
    "MrFlowPixArtSigmaPreset": "PixArt Sigma MrFlow Preset",
    "MrFlowSD15Preset": "SD1.5 MrFlow Preset",
    "MrFlowWanPreset": "Wan MrFlow Preset",
    "MrFlowHunyuanVideoPreset": "Hunyuan Video MrFlow Preset",
    "MrFlowLTXVPreset": "LTXV MrFlow Preset",
    "MrFlowCogVideoXPreset": "CogVideoX MrFlow Preset",
    "MrFlowSigmas": "MrFlow Sigmas (SIGMAS export)",
    "MrFlowMultiUpscaleEncode": "MrFlow Multi Upscale + Encode",
    "MrFlowVideoUpscaleEncode": "MrFlow Video Upscale + Encode",
    "MrFlowMultiRefine": "MrFlow Multi Refine",
}
