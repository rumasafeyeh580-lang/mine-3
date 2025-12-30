from __future__ import annotations

import time
from typing import Optional
from pathlib import Path
import json

import torch
from PIL import Image
from lakonlab.pipelines.pipeline_piflux2 import PiFlux2Pipeline
from lakonlab.models.diffusions.schedulers import FlowMapSDEScheduler
from pydantic import BaseModel, Field

from config import Settings
from logger_config import logger


class TextPrompting(BaseModel):
    prompt: str = Field(alias="positive")
    negative_prompt: Optional[str] = Field(default=None, alias="negative")


class Flux2Module:
    """Flux2 module for multi-angle image generation operations."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.pipe = None
        self.device = f"cuda:{settings.flux_gpu}" if torch.cuda.is_available() else "cpu"
        self.dtype = self._resolve_dtype(settings.flux_dtype)
        self.gpu_index = settings.flux_gpu

    async def startup(self) -> None:
        """Initialize the Flux2 pipeline."""
        logger.info("Initializing Flux2Module...")
        await self._load_pipeline()
        logger.success("Flux2Module ready.")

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
        logger.info("Flux2Module closed.")

    def is_ready(self) -> bool:
        """Check if pipeline is loaded and ready."""
        return self.pipe is not None

    async def _load_pipeline(self) -> None:
        """Load the Flux2 pipeline with LoRA."""
        if torch.cuda.is_available():
            try:
                torch.cuda.set_device(self.gpu_index)
            except Exception as err:
                logger.warning(f"Failed to set CUDA device ({self.gpu_index}): {err}")

        t1 = time.time()

        logger.info(f"Loading PiFlux2 pipeline from {self.settings.flux_model_path}...")
        # Load the base FLUX.2-dev pipeline with 4-bit quantization (PiFlux2Pipeline)
        self.pipe = PiFlux2Pipeline.from_pretrained(
            self.settings.flux_model_path,
            torch_dtype=self.dtype
        )
        
        # Load piflow adapter for multi-angle control
        if self.settings.flux_piflow_adapter_repo:
            logger.info(f"Loading PiFlow adapter from {self.settings.flux_piflow_adapter_repo}...")
            try:
                adapter_name = self.pipe.load_piflow_adapter(
                    self.settings.flux_piflow_adapter_repo,
                    subfolder=self.settings.flux_piflow_adapter_subfolder,
                    target_module_name='transformer'
                )
                logger.success(f"PiFlow adapter '{adapter_name}' loaded successfully.")
            except Exception as e:
                logger.warning(f"Failed to load PiFlow adapter: {e}. Continuing without adapter.")
        
        # Set up FlowMapSDEScheduler with fixed shift
        logger.info("Setting up FlowMapSDEScheduler...")
        try:
            self.pipe.scheduler = FlowMapSDEScheduler.from_config(
                self.pipe.scheduler.config,
                shift=3.2,
                use_dynamic_shifting=False,
                final_step_size_scale=0.5
            )
            logger.success("FlowMapSDEScheduler configured successfully.")
        except Exception as e:
            logger.warning(f"Failed to configure FlowMapSDEScheduler: {e}. Using default scheduler.")

        # Move model pipe to device
        self.pipe = self.pipe.to(self.device)

        load_time = time.time() - t1
        logger.success(f"Flux2 pipeline ready (loading: {load_time:.2f}s). Loaded on {self.device} with dtype={self.dtype}.")

    def _resolve_dtype(self, dtype: str) -> torch.dtype:
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        resolved = mapping.get(dtype.lower(), torch.float16)
        if not torch.cuda.is_available() and resolved in {torch.float16, torch.bfloat16}:
            return torch.float32
        return resolved

    def generate_angle_view(self, prompt_image: Image.Image, prompt: str, seed: int):
        """
        Generate an image from a specific angle view using Flux2.

        Args:
            prompt_image: The input image to use for image-to-image generation.
            prompt: The angle prompt (e.g., "<sks> front-left quarter view eye level shot close-up").
            seed: Random seed for generation

        Returns:
            The generated image from the specified angle.
        """
        if self.pipe is None:
            logger.error("Flux2 Model is not loaded")
            raise RuntimeError("Flux2 Model is not loaded")

        try:
            start_time = time.time()

            # Prepare generator for seed
            generator = None
            if seed is not None:
                # Use CUDA device for generator if available, otherwise CPU
                gen_device = "cuda" if torch.cuda.is_available() else "cpu"
                generator = torch.Generator(device=gen_device).manual_seed(seed)

            # Prepare pipeline arguments
            # FLUX.2 uses image parameter as a list of reference images (up to 10)
            pipe_kwargs = {
                "image": [prompt_image],  # List of reference images
                "height": self.settings.flux_height,
                "width": self.settings.flux_width,
                "guidance_scale": self.settings.flux_guidance_scale,
                "num_inference_steps": self.settings.flux_num_inference_steps,
                "generator": generator,
            }

            # Run the PiFlux2Pipeline with multi-image reference
            logger.info(f"Generating angle view with PiFlux2: {prompt[:80]}...")
            result = self.pipe(
                prompt=prompt,
                **pipe_kwargs
            )

            generation_time = time.time() - start_time
            generated_image = result.images[0]

            logger.success(f"Angle view generated in {generation_time:.2f}s, Size: {generated_image.size}, Seed: {seed}")

            return generated_image

        except Exception as e:
            logger.error(f"Error generating angle view: {e}")
            raise e

