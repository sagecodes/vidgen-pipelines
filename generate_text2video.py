"""
LTX-2 Text-to-Video Generation

Generates a video from a text prompt using the LTX-2 19B model via HuggingFace Diffusers.

Requirements:
  - CUDA GPU with sufficient VRAM (~24GB+ recommended, ~10GB with CPU offloading)
  - Python >= 3.12, CUDA > 12.7, PyTorch >= 2.7
  - Install: pip install -r requirements.txt

Usage:
  python generate_text2video.py
  python generate_text2video.py --prompt "A cat playing piano" --output cat_piano.mp4
  python generate_text2video.py --num-frames 25 --steps 20  # quick test
"""

import argparse

from dotenv import load_dotenv
load_dotenv()

import torch
from diffusers import LTX2Pipeline
from diffusers.pipelines.ltx2.export_utils import encode_video


def parse_args():
    parser = argparse.ArgumentParser(description="LTX-2 Text-to-Video generation")
    parser.add_argument("--prompt", type=str, default=None, help="Text prompt")
    parser.add_argument(
        "--prompt-file", type=str, default=None,
        help="Path to a text file containing the prompt (one prompt per file)",
    )
    parser.add_argument(
        "--negative-prompt",
        type=str,
        default="worst quality, inconsistent motion, blurry, jittery, distorted",
    )
    parser.add_argument("--width", type=int, default=768, help="Width (must be divisible by 32)")
    parser.add_argument("--height", type=int, default=512, help="Height (must be divisible by 32)")
    parser.add_argument(
        "--num-frames", type=int, default=121, help="Number of frames (must be 8n+1, e.g. 9,17,25,33,...,121)"
    )
    parser.add_argument("--fps", type=float, default=24.0, help="Frame rate")
    parser.add_argument("--steps", type=int, default=40, help="Number of inference steps")
    parser.add_argument("--guidance-scale", type=float, default=4.0, help="Classifier-free guidance scale")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--output", type=str, default="output_t2v.mp4", help="Output video path")
    parser.add_argument(
        "--model",
        type=str,
        default="Lightricks/LTX-2",
        help="Model ID on HuggingFace Hub",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="CUDA device")
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve prompt
    if args.prompt_file:
        with open(args.prompt_file) as f:
            args.prompt = f.read().strip()
    elif args.prompt is None:
        args.prompt = (
            "A woman with long brown hair and light skin smiles at another woman "
            "with long blonde hair. The woman with brown hair wears a black jacket "
            "and has a small, barely noticeable mole on her right cheek. The camera "
            "angle is a close-up, focused on the woman with brown hair's face. The "
            "lighting is warm and natural, likely from the setting sun, casting a "
            "soft glow on the scene. The scene appears to be real-life footage."
        )

    # Validate dimensions
    assert args.width % 32 == 0, f"Width must be divisible by 32, got {args.width}"
    assert args.height % 32 == 0, f"Height must be divisible by 32, got {args.height}"
    assert (args.num_frames - 1) % 8 == 0, (
        f"num_frames must be 8n+1 (e.g. 9,17,25,...,121), got {args.num_frames}"
    )

    print(f"Loading model: {args.model}")
    pipe = LTX2Pipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload(device=args.device)

    generator = None
    if args.seed is not None:
        generator = torch.Generator(args.device).manual_seed(args.seed)

    print(f"Generating video: {args.width}x{args.height}, {args.num_frames} frames, {args.steps} steps")
    video, audio = pipe(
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