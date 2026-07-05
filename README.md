# comfyui-mrflow-multi

MrFlow staged-sampling acceleration (training-free) as ComfyUI custom nodes, for 18
image and 4 video model families — SDXL/Illustrious/Pony/NoobAI/Kolors/SD1.5
(eps-prediction) through Flux 1/2, SD3.5, Chroma, HiDream, Lumina 2, Anima, Krea-2,
Pony v7, Sana, Z-Image Turbo, PixArt-Σ (flow/DiT) to Wan, Hunyuan Video, LTXV, and
CogVideoX (video).

**The node pack lives in [`ComfyUI-MrFlow-Multi/`](ComfyUI-MrFlow-Multi/) — see its
[README](ComfyUI-MrFlow-Multi/README.md) for install, node docs, presets, and status.**
Starter graphs are in [`workflows/`](workflows/), design notes in `DESIGN.md` /
`DESIGN-PHASE2.md`, tests in `tests/` (`uv run --with torch --with pytest python -m
pytest tests/ -q`).

Method credit: [MrFlow](https://github.com/Xingyu-Zheng/MrFlow) by Xingyu-Zheng et al.
(arXiv:2607.01642). Porting patterns based on
[Rebels_MrFlow](https://github.com/RealRebelAI/Rebels_MrFlow). Apache-2.0.
