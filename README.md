# diff-video

Video generation examples using [LTX-2](https://huggingface.co/Lightricks/LTX-2) (19B parameter DiT model) with HuggingFace Diffusers.

LTX-2 generates synchronized **video and audio** from text prompts or images in a single model.

## Prerequisites

- Python >= 3.12
- CUDA > 12.7
- PyTorch >= 2.7
- NVIDIA GPU with 10GB+ VRAM (24GB+ recommended)

> LTX-2 requires diffusers from the `main` branch (not yet in a stable release).

## Setup

```bash
git clone <this-repo>
cd diff-video

uv sync
```

Or install manually:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Scripts

### Text-to-Video

Generate a video from a text prompt.

```bash
# Default prompt and settings (768x512, 121 frames, 40 steps)
uv run generate_text2video.py

# Custom prompt
uv run generate_text2video.py --prompt "A cat exploring a sunlit garden" --output cat.mp4

# Quick test with fewer frames and steps
uv run generate_text2video.py --prompt "Ocean waves crashing on rocks" --num-frames 25 --steps 20 --output waves.mp4

# Reproducible output with a seed
uv run generate_text2video.py --prompt "A timelapse of clouds" --seed 42 --output clouds.mp4
```

### Image-to-Video

Animate an input image with a guiding text prompt.

```bash
# From a local image
uv run generate_img2video.py --image photo.png --prompt "The scene comes alive with gentle motion"

# From a URL
uv run generate_img2video.py \
  --image "https://huggingface.co/datasets/a-r-r-o-w/tiny-meme-dataset-captioned/resolve/main/images/8.png" \
  --prompt "A young girl stands calmly as a house fire rages behind her" \
  --output fire_girl.mp4

# Custom resolution
uv run generate_img2video.py --image photo.png --width 1024 --height 576 --num-frames 57
```

### Two-Stage (Production Quality)

Highest quality output using a three-step pipeline:

1. Generate video at target resolution with classifier-free guidance
2. Upsample latents 2x with a spatial upscaler
3. Refine with a distilled LoRA for sharper detail

```bash
# Default settings
uv run generate_t2v_twostage.py

# Custom prompt
uv run generate_t2v_twostage.py --prompt "A beautiful sunset over the ocean" --output sunset.mp4
```

> Two-stage requires more VRAM (~24GB+) and takes longer than single-stage generation.

## CLI Reference

All scripts share these common arguments:

| Argument | Default | Description |
|---|---|---|
| `--prompt` | *(varies)* | Text prompt describing the video |
| `--negative-prompt` | `"worst quality, ..."` | What to avoid in generation |
| `--width` | `768` | Video width in pixels (must be divisible by 32) |
| `--height` | `512` | Video height in pixels (must be divisible by 32) |
| `--num-frames` | `121` | Number of frames (must be 8n+1: 9, 17, 25, ..., 121) |
| `--fps` | `24.0` | Output frame rate |
| `--steps` | `40` | Denoising steps (more = higher quality, slower) |
| `--guidance-scale` | `4.0` | CFG scale (higher = closer to prompt) |
| `--seed` | `None` | Random seed for reproducibility |
| `--output` | `output_*.mp4` | Output file path |
| `--model` | `Lightricks/LTX-2` | HuggingFace model ID |
| `--device` | `cuda:0` | CUDA device |

`generate_img2video.py` also requires:

| Argument | Description |
|---|---|
| `--image` | **(required)** Path or URL to the input image |

## Dimension Constraints

LTX-2 has strict requirements on input dimensions:

- **Width and Height** must be divisible by **32** (e.g., 512, 576, 640, 768, 1024)
- **Frame count** must follow the formula **8n + 1** (e.g., 9, 17, 25, 33, 41, 49, 57, 65, 73, 81, 89, 97, 105, 113, 121)

The scripts validate these constraints before running.

## Model Variants

The `--model` flag accepts any LTX-2 checkpoint from the Hub:

| Checkpoint | Notes |
|---|---|
| `Lightricks/LTX-2` | Full 19B model (bf16), default |
| `Lightricks/LTX-2` with subfolder `ltx-2-19b-dev-fp8` | FP8 quantized (lower VRAM) |
| `rootonchair/LTX-2-19b-distilled` | Distilled, 8 steps, CFG=1 (faster) |

## Speed vs Quality Presets

Trade off generation time against output quality by adjusting `--num-frames`, `--steps`, and resolution.

### Quick Test (~2-5 min)

Minimal settings to verify everything works. Short clip, low step count.

```bash
uv run generate_text2video.py \
  --prompt "A cat exploring a sunlit garden" \
  --num-frames 25 --steps 20 --width 512 --height 320 \
  --output quick_test.mp4
```

### Fast Draft (~10-15 min)

Reasonable quality for previewing ideas. Good enough to evaluate prompt and motion.

```bash
uv run generate_text2video.py \
  --prompt "A cat exploring a sunlit garden" \
  --num-frames 57 --steps 25 --width 768 --height 512 \
  --output draft.mp4
```

### Default Quality (~20-40 min)

Full frame count and step count. Good quality for most uses.

```bash
uv run generate_text2video.py \
  --prompt "A cat exploring a sunlit garden" \
  --num-frames 121 --steps 40 --width 768 --height 512 \
  --output default.mp4
```

### Production Quality (~45-90 min)

Two-stage pipeline with 2x latent upscaling and distilled LoRA refinement. Best possible output.

```bash
uv run generate_t2v_twostage.py \
  --prompt "A cat exploring a sunlit garden" \
  --num-frames 121 --width 768 --height 512 \
  --output production.mp4
```

### Summary

| Preset | Frames | Steps | Resolution | Approx. Time (DGX Spark) |
|---|---|---|---|---|
| Quick Test | 25 | 20 | 512x320 | ~2-5 min |
| Fast Draft | 57 | 25 | 768x512 | ~10-15 min |
| Default | 121 | 40 | 768x512 | ~20-40 min |
| Production (two-stage) | 121 | 40+3 | 768x512 -> 2x upscale | ~45-90 min |

> Times are estimates for a DGX Spark (GB10 GPU) with CPU offloading enabled. Datacenter GPUs (A100, H100) will be significantly faster.

## Tips

- **Low VRAM?** All scripts use `enable_sequential_cpu_offload()` to keep only the active model component on GPU. This brings the minimum down to ~10GB.
- **Better prompts?** Be descriptive about camera angle, lighting, motion, and scene details. See the [LTX-2 prompting guide](https://ltx.video/blog/how-to-prompt-for-ltx-2).
- **Audio** is generated automatically alongside video and muxed into the output MP4.
- **Monitor GPU usage** while generating with `watch -n 1 nvidia-smi`.

## Links

- [LTX-2 on HuggingFace](https://huggingface.co/Lightricks/LTX-2)
- [LTX-2 GitHub](https://github.com/Lightricks/LTX-2)
- [LTX-2 Paper](https://arxiv.org/abs/2601.03233)
- [Diffusers LTX-2 Docs](https://huggingface.co/docs/diffusers/main/en/api/pipelines/ltx2)