from __future__ import annotations

import time
from typing import Optional
from pathlib import Path
import json

import torch
from PIL import Image
from diffusers import FluxImg2ImgPipeline
from pydantic import BaseModel, Field

from config import Settings
from logger_config import logger


class TextPrompting(BaseModel):
    prompt: str = Field(alias="positive")
    negative_prompt: Optional[str] = Field(default=None, alias="negative")


class FluxKreaModule:
    """Flux Krea module for image editing operations."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.pipe = None
        self.device = f"cuda:{settings.flux_gpu}" if torch.cuda.is_available() else "cpu"
        self.dtype = self._resolve_dtype(settings.flux_dtype)
        self.gpu_index = settings.flux_gpu
        
        self.prompt_path = settings.flux_prompt_path
        self.prompting = self._set_prompting()

    async def startup(self) -> None:
        """Initialize the Flux Krea pipeline."""
        logger.info("Initializing FluxKreaModule...")
        await self._load_pipeline()
        logger.success("FluxKreaModule ready.")

    async def shutdown(self) -> None:
        """Shutdown the pipeline and free resources."""
        if self.pipe:
            try:
                self.pipe.to("cpu")
            except Exception:
                pass
        self.pipe = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("FluxKreaModule closed.")

    def is_ready(self) -> bool:
        """Check if pipeline is loaded and ready."""
        return self.pipe is not None

    async def _load_pipeline(self) -> None:
        """Load the Flux Krea pipeline with LoRA."""
        if torch.cuda.is_available():
            try:
                torch.cuda.set_device(self.gpu_index)
            except Exception as err:
                logger.warning(f"Failed to set CUDA device ({self.gpu_index}): {err}")

        t1 = time.time()

        logger.info(f"Loading Flux Krea pipeline from {self.settings.flux_model_path}...")
        # Load the base FLUX.1-Krea-dev pipeline
        self.pipe = FluxImg2ImgPipeline.from_pretrained(
            self.settings.flux_model_path,
            torch_dtype=self.dtype
        )

        # Apply the Flux Krea Blaze LoRA weights
        if self.settings.flux_lora_repo:
            logger.info(f"Loading Flux Krea LoRA from {self.settings.flux_lora_repo}...")
            try:
                self.pipe.load_lora_weights(self.settings.flux_lora_repo)
                logger.success("Flux Krea LoRA loaded successfully.")
            except Exception as e:
                logger.warning(f"Failed to load Flux Krea LoRA: {e}. Continuing without LoRA.")

        # Move model pipe to device
        self.pipe = self.pipe.to(self.device)

        load_time = time.time() - t1
        logger.success(f"Flux Krea pipeline ready (loading: {load_time:.2f}s). Loaded on {self.device} with dtype={self.dtype}.")

    def _resolve_dtype(self, dtype: str) -> torch.dtype:
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        resolved = mapping.get(dtype.lower(), torch.bfloat16)
        if not torch.cuda.is_available() and resolved in {torch.float16, torch.bfloat16}:
            return torch.float32
        return resolved

    def _set_prompting(self) -> TextPrompting:
        """Load prompting from JSON file."""
        if not self.prompt_path.exists():
            logger.warning(f"Prompt file not found at {self.prompt_path}, using default")
            return TextPrompting(positive="", negative="")
        
        with open(self.prompt_path, "r") as f:
            data = json.load(f)
            return TextPrompting.model_validate(data)

    def edit_image(self, prompt_image: Image.Image, seed: int, prompt: Optional[str] = None):
        """
        Edit the image using Flux Krea.

        Args:
            prompt_image: The input image to edit.
            seed: Random seed for generation
            prompt: Optional prompt override

        Returns:
            The edited image.
        """
        if self.pipe is None:
            logger.error("Flux Krea Model is not loaded")
            raise RuntimeError("Flux Krea Model is not loaded")

        try:
            start_time = time.time()

            # Get prompt from settings or use provided
            if prompt:
                final_prompt = prompt
                final_negative_prompt = None
            else:
                prompting = self.prompting.model_dump()
                final_prompt = prompting.get("prompt", "")
                final_negative_prompt = prompting.get("negative_prompt")

            # Prepare generator for seed
            generator = None
            if seed is not None:
                generator = torch.Generator(device=self.device).manual_seed(seed)

            # Prepare pipeline arguments
            pipe_kwargs = {
                "image": prompt_image,
                "strength": self.settings.flux_strength,
                "height": self.settings.flux_height,
                "width": self.settings.flux_width,
                "guidance_scale": self.settings.flux_guidance_scale,
                "num_inference_steps": self.settings.flux_num_inference_steps,
                "generator": generator,
            }
            
            # Add negative prompt if available and supported
            if final_negative_prompt:
                pipe_kwargs["negative_prompt"] = final_negative_prompt

            # Run the Flux pipeline with image editing
            logger.info(f"Editing image with Flux Krea: {final_prompt[:80]}...")
            result = self.pipe(
                prompt=final_prompt,
                **pipe_kwargs
            )

            generation_time = time.time() - start_time
            image_edited = result.images[0]

            logger.success(f"Edited image generated in {generation_time:.2f}s, Size: {image_edited.size}, Seed: {seed}")

            return image_edited

        except Exception as e:
            logger.error(f"Error generating image: {e}")
            raise e

