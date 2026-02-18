"""
LTX-2 Image-to-Video Generation

Generates a video from an input image + text prompt using the LTX-2 19B model.

Requirements:
  - CUDA GPU with sufficient VRAM (~24GB+ recommended, ~10GB with CPU offloading)
  - Python >= 3.12, CUDA > 12.7, PyTorch >= 2.7
  - Install: pip install -r requirements.txt

Usage:
  python generate_img2video.py --image input.png --prompt "The scene comes alive with motion"
  python generate_img2video.py --image input.png --output animated.mp4
"""

import argparse

from dotenv import load_dotenv
load_dotenv()

import torch
from diffusers import LTX2ImageToVideoPipeline
from diffusers.pipelines.ltx2.export_utils import encode_video
from diffusers.utils import load_image


def parse_args():
    parser = argparse.ArgumentParser(description="LTX-2 Image-to-Video generation")
    parser.add_argument("--image", type=str, required=True, help="Path or URL to input image")
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "The scene gradually comes to life with subtle, natural motion. "
            "The camera slowly pans across the scene, revealing more detail."
        ),
    )
    parser.add_argument(
        "--negative-prompt",
        type=str,
        default="worst quality, inconsistent motion, blurry, jittery, distorted",
    )
    parser.add_argument("--width", type=int, default=768, help="Width (must be divisible by 32)")
    parser.add_argument("--height", type=int, default=512, help="Height (must be divisible by 32)")
    parser.add_argument(
        "--num-frames", type=int, default=121, help="Number of frames (must be 8n+1)"
    )
    parser.add_argument("--fps", type=float, default=24.0, help="Frame rate")
    parser.add_argument("--steps", type=int, default=40, help="Number of inference steps")
    parser.add_argument("--guidance-scale", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--output", type=str, default="output_i2v.mp4", help="Output video path")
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

    print(f"Loading image: {args.image}")
    image = load_image(args.image)

    print(f"Loading model: {args.model}")
    pipe = LTX2ImageToVideoPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload(device=args.device)

    generator = None
    if args.seed is not None:
        generator = torch.Generator(args.device).manual_seed(args.seed)

    print(f"Generating video: {args.width}x{args.height}, {args.num_frames} frames, {args.steps} steps")
    video, audio = pipe(
        image=image,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        width=args.width,
        height=args.height,
        num_frames=args.num_frames,
        frame_rate=args.fps,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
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