"""
LTX-2 Two-Stage Text-to-Video Generation (Production Quality)

Stage 1: Generate video at target resolution with CFG
Stage 2: Upsample 2x and refine with distilled LoRA for higher fidelity

This produces the highest quality output but requires more VRAM and time.

Requirements:
  - CUDA GPU with ~24GB+ VRAM
  - Python >= 3.12, CUDA > 12.7, PyTorch >= 2.7
  - Install: pip install -r requirements.txt

Usage:
  python generate_t2v_twostage.py
  python generate_t2v_twostage.py --prompt "A beautiful sunset over the ocean" --output sunset.mp4
"""

import argparse

from dotenv import load_dotenv
load_dotenv()

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.ltx2 import LTX2Pipeline, LTX2LatentUpsamplePipeline
from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
from diffusers.pipelines.ltx2.utils import STAGE_2_DISTILLED_SIGMA_VALUES
from diffusers.pipelines.ltx2.export_utils import encode_video


def parse_args():
    parser = argparse.ArgumentParser(description="LTX-2 Two-Stage Text-to-Video")
    parser.add_argument(
        "--prompt", type=str, default="A beautiful sunset over the ocean"
    )
    parser.add_argument(
        "--negative-prompt",
        type=str,
        default=(
            "shaky, glitchy, low quality, worst quality, deformed, distorted, "
            "disfigured, motion smear, motion artifacts, fused fingers, "
            "bad anatomy, weird hand, ugly, transition, static."
        ),
    )
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--num-frames", type=int, default=121)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=str, default="output_twostage.mp4")
    parser.add_argument("--model", type=str, default="Lightricks/LTX-2")
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()

    assert args.width % 32 == 0, f"Width must be divisible by 32, got {args.width}"
    assert args.height % 32 == 0, f"Height must be divisible by 32, got {args.height}"
    assert (args.num_frames - 1) % 8 == 0, (
        f"num_frames must be 8n+1 (e.g. 9,17,25,...,121), got {args.num_frames}"
    )

    # --- Stage 1: Generate at target resolution ---
    print("=== Stage 1: Generating base video ===")
    pipe = LTX2Pipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload(device=args.device)

    generator = None
    if args.seed is not None:
        generator = torch.Generator(args.device).manual_seed(args.seed)

    video_latent, audio_latent = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        width=args.width,
        height=args.height,
        num_frames=args.num_frames,
        frame_rate=args.fps,
        num_inference_steps=40,
        guidance_scale=4.0,
        generator=generator,
        output_type="latent",
        return_dict=False,
    )

    # --- Latent upsampling (2x spatial) ---
    print("=== Upsampling latents 2x ===")
    latent_upsampler = LTX2LatentUpsamplerModel.from_pretrained(
        args.model, subfolder="latent_upsampler", torch_dtype=torch.bfloat16
    )
    upsample_pipe = LTX2LatentUpsamplePipeline(vae=pipe.vae, latent_upsampler=latent_upsampler)
    upsample_pipe.enable_model_cpu_offload(device=args.device)

    upscaled_video_latent = upsample_pipe(
        latents=video_latent,
        output_type="latent",
        return_dict=False,
    )[0]

    # --- Stage 2: Refine with distilled LoRA ---
    print("=== Stage 2: Refining with distilled LoRA ===")
    pipe.load_lora_weights(
        args.model,
        adapter_name="stage_2_distilled",
        weight_name="ltx-2-19b-distilled-lora-384.safetensors",
    )
    pipe.set_adapters("stage_2_distilled", 1.0)
    pipe.vae.enable_tiling()

    # Switch scheduler for Stage 2
    new_scheduler = FlowMatchEulerDiscreteScheduler.from_config(
        pipe.scheduler.config, use_dynamic_shifting=False, shift_terminal=None
    )
    pipe.scheduler = new_scheduler

    video, audio = pipe(
        latents=upscaled_video_latent,
        audio_latents=audio_latent,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=3,
        noise_scale=STAGE_2_DISTILLED_SIGMA_VALUES[0],
        sigmas=STAGE_2_DISTILLED_SIGMA_VALUES,
        guidance_scale=1.0,
        output_type="np",
        return_dict=False,
    )

    print(f"Saving video to: {args.output}")
    encode_video(
        video[0],
        fps=args.fps,
        audio=audio[0].float().cpu(),
        audio_sample_rate=pipe.vocoder.config.output_sampling_rate,
        output_path=args.output,
    )
    print("Done!")


if __name__ == "__main__":
    main()