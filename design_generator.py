"""
Module: design_generator.py
Step 11: Design Generation using Stable Diffusion img2img
Generates redesigned room images based on prompt and edge structural guidance.
"""
import os
import threading
import cv2
import numpy as np
from PIL import Image

_PIPE_LOCK = threading.Lock()
_PIPE = None
_COMPEL = None
_DEVICE = None


def _compute_target_size(orig_w: int, orig_h: int, max_side: int) -> tuple:
    """Compute aspect-preserving (width, height) rounded to multiples of 8."""
    scale = max_side / max(orig_w, orig_h)
    w = max(64, (int(round(orig_w * scale)) // 8) * 8)
    h = max(64, (int(round(orig_h * scale)) // 8) * 8)
    return w, h


def _get_pipeline():
    """Load and cache the Stable Diffusion img2img pipeline and Compel helper."""
    global _PIPE, _COMPEL, _DEVICE
    with _PIPE_LOCK:
        if _PIPE is not None:
            return _PIPE, _COMPEL, _DEVICE

        import torch
        from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        model_id = "runwayml/stable-diffusion-v1-5"

        load_kwargs = {
            "torch_dtype": dtype,
            "safety_checker": None,
            "requires_safety_checker": False,
        }

        try:
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                model_id, local_files_only=True, **load_kwargs
            )
        except OSError:
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                model_id, **load_kwargs
            )

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to(device)
        if device == "cpu":
            pipe.enable_attention_slicing()

        compel_helper = None
        try:
            from compel import Compel
            compel_helper = Compel(
                tokenizer=pipe.tokenizer,
                text_encoder=pipe.text_encoder,
                truncate_long_prompts=False,
            )
        except Exception:
            compel_helper = None

        _PIPE = pipe
        _COMPEL = compel_helper
        _DEVICE = device
        return _PIPE, _COMPEL, _DEVICE


def generate_designs(preprocessed_frames: list,
                     prompt: str,
                     negative_prompt: str,
                     output_dir: str,
                     strength: float = 0.6,
                     guidance_scale: float = 7.5,
                     num_inference_steps: int = 30) -> list:
    """
    Generate redesigned room images using Stable Diffusion img2img.
    Uses cached pipeline, aspect-preserving sizing, and Compel long-prompt encoding.
    Falls back to enhanced mock images in demo mode.
    """
    try:
        import torch

        pipe, compel_helper, device = _get_pipeline()

        # Adapt step count and resolution for CPU vs CUDA responsiveness
        if device == "cpu":
            max_side = 384
            steps = min(num_inference_steps, 10)
        else:
            max_side = 512
            steps = min(num_inference_steps, 20)

        prompt_kwargs = {}
        if compel_helper is not None:
            pe = compel_helper(prompt)
            ne = compel_helper(negative_prompt)
            pe, ne = compel_helper.pad_conditioning_tensors_to_same_length([pe, ne])
            prompt_kwargs["prompt_embeds"] = pe
            prompt_kwargs["negative_prompt_embeds"] = ne
        else:
            prompt_kwargs["prompt"] = prompt
            prompt_kwargs["negative_prompt"] = negative_prompt

        output_paths = []
        with torch.no_grad():
            for i, frame_data in enumerate(preprocessed_frames):   # ALL walls
                raw_bgr = frame_data.get('raw')
                if raw_bgr is None:
                    raw_bgr = frame_data['original']

                orig_h, orig_w = raw_bgr.shape[:2]
                tw, th = _compute_target_size(orig_w, orig_h, max_side)
                img_np = cv2.resize(raw_bgr, (tw, th), interpolation=cv2.INTER_AREA)
                img_pil = Image.fromarray(img_np[..., ::-1])  # BGR->RGB

                result = pipe(
                    image=img_pil,
                    strength=strength,
                    guidance_scale=guidance_scale,
                    num_inference_steps=steps,
                    **prompt_kwargs,
                ).images[0]

                # Upscale back to original frame dimensions (capped at 768px max side)
                out_w, out_h = _compute_target_size(orig_w, orig_h, min(768, max(orig_w, orig_h)))
                if result.size != (out_w, out_h):
                    result = result.resize((out_w, out_h), Image.Resampling.LANCZOS)

                out_path = os.path.join(output_dir, f'design_{i}.png')
                result.save(out_path)
                output_paths.append(out_path)

        return output_paths

    except Exception as e:
        print(f"[Design Generator] Stable Diffusion unavailable: {e}. Using mock output.")
        return _generate_mock_designs(preprocessed_frames, prompt, output_dir)


def _generate_mock_designs(preprocessed_frames: list,
                           prompt: str,
                           output_dir: str) -> list:
    """
    Demo fallback: Apply color grading and artistic filters to simulate redesign.
    This simulates the output when Stable Diffusion is not available.
    """
    prompt_lower = prompt.lower()
    warm = 'warm' in prompt_lower or 'terracotta' in prompt_lower or 'amber' in prompt_lower
    cool = 'cool' in prompt_lower or 'blue' in prompt_lower or 'silver' in prompt_lower
    dark = 'dark' in prompt_lower or 'charcoal' in prompt_lower or 'navy' in prompt_lower

    output_paths = []
    for i, frame_data in enumerate(preprocessed_frames):         # ALL walls
        raw_bgr = frame_data.get('raw')
        img = (raw_bgr if raw_bgr is not None else frame_data['original']).copy()
        orig_h, orig_w = img.shape[:2]
        tw, th = _compute_target_size(orig_w, orig_h, min(768, max(orig_w, orig_h)))
        img = cv2.resize(img, (tw, th))

        # Simulate stylized redesign with color grading
        img_float = img.astype(np.float32)

        if warm:
            img_float[:, :, 2] = np.clip(img_float[:, :, 2] * 1.25, 0, 255)  # boost red
            img_float[:, :, 1] = np.clip(img_float[:, :, 1] * 1.1, 0, 255)   # boost green
            img_float[:, :, 0] = np.clip(img_float[:, :, 0] * 0.85, 0, 255)  # reduce blue
        elif cool:
            img_float[:, :, 0] = np.clip(img_float[:, :, 0] * 1.25, 0, 255)  # boost blue
            img_float[:, :, 2] = np.clip(img_float[:, :, 2] * 0.85, 0, 255)  # reduce red
        elif dark:
            img_float = img_float * 0.7
        else:
            # Neutral: slight warmth and brightness
            img_float = np.clip(img_float * 1.1 + 10, 0, 255)

        # Apply slight bilateral filter for painterly effect
        img_out = cv2.bilateralFilter(img_float.astype(np.uint8), 9, 75, 75)

        # Add subtle vignette
        rows, cols = img_out.shape[:2]
        kernel_x = cv2.getGaussianKernel(cols, cols * 0.6)
        kernel_y = cv2.getGaussianKernel(rows, rows * 0.6)
        kernel = kernel_y * kernel_x.T
        mask = kernel / kernel.max()
        vignette = (img_out * mask[:, :, np.newaxis]).astype(np.uint8)

        out_path = os.path.join(output_dir, f'design_{i}.png')
        cv2.imwrite(out_path, vignette)
        output_paths.append(out_path)

    return output_paths
