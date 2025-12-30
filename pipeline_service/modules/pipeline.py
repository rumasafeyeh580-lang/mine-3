from __future__ import annotations

import base64
import io
import time
from datetime import datetime
from typing import Optional

from PIL import Image
import torch
import gc

from config import Settings, settings
from logger_config import logger
from schemas import (
    GenerateRequest,
    GenerateResponse,
    TrellisParams,
    TrellisRequest,
    TrellisResult,
)
from modules.image_edit.flux2_module import Flux2Module
from modules.background_removal.rmbg_manager import BackgroundRemovalService
from modules.gs_generator.trellis_manager import TrellisService
from modules.utils import (
    secure_randint,
    set_random_seed,
    decode_image,
    to_png_base64,
)


class GenerationPipeline:
    def __init__(self, settings: Settings = settings):
        self.settings = settings

        # Initialize modules
        self.flux2 = Flux2Module(settings)
        self.rmbg = BackgroundRemovalService(settings)
        self.trellis = TrellisService(settings)

    async def startup(self) -> None:
        """Initialize all pipeline components."""
        logger.info("Starting pipeline")
        self.settings.output_dir.mkdir(parents=True, exist_ok=True)

        await self.flux2.startup()
        await self.rmbg.startup()
        await self.trellis.startup()

        logger.info("Warming up generator...")
        await self.warmup_generator()
        self._clean_gpu_memory()

        logger.success("Warmup is complete. Pipeline ready to work.")

    async def shutdown(self) -> None:
        """Shutdown all pipeline components."""
        logger.info("Closing pipeline")

        # Shutdown all modules
        await self.flux2.shutdown()
        await self.rmbg.shutdown()
        await self.trellis.shutdown()

        logger.info("Pipeline closed.")

    def _clean_gpu_memory(self) -> None:
        """
        Clean the GPU memory.
        """
        gc.collect()
        torch.cuda.empty_cache()

    async def warmup_generator(self) -> None:
        """Function for warming up the generator"""

        temp_image = Image.new("RGB", (64, 64), color=(128, 128, 128))
        buffer = io.BytesIO()
        temp_image.save(buffer, format="PNG")
        temp_image_bytes = buffer.getvalue()
        await self.generate_from_upload(temp_image_bytes, seed=42)

    async def generate_from_upload(self, image_bytes: bytes, seed: int) -> bytes:
        """
        Generate 3D model from uploaded image file and return PLY as bytes.

        Args:
            image_bytes: Raw image bytes from uploaded file

        Returns:
            PLY file as bytes
        """
        # Encode to base64
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")

        # Create request
        request = GenerateRequest(
            prompt_image=image_base64, prompt_type="image", seed=seed
        )

        # Generate
        response = await self.generate_gs(request)

        # Return binary PLY
        if not response.ply_file_base64:
            raise ValueError("PLY generation failed")

        return response.ply_file_base64  # bytes

    async def generate_gs(self, request: GenerateRequest) -> GenerateResponse:
        """
        Execute full generation pipeline.

        Args:
            request: Generation request with prompt and settings

        Returns:
            GenerateResponse with generated assets
        """
        t1 = time.time()
        logger.info(f"New generation request")

        # Set seed
        if request.seed < 0:
            request.seed = secure_randint(0, 10000)
            set_random_seed(request.seed)
        else:
            set_random_seed(request.seed)

        # Decode input image
        image = decode_image(request.prompt_image)

        # 1. Remove background from original image first
        original_image_without_background = self.rmbg.remove_background(image)
        logger.info("Removed background from original image")

        # 2. Generate two angle views using Flux2
        angle_prompts = [
            "<sks> front-left quarter view mid-angle shot medium shot",
            "<sks> back-right quarter view mid-angle shot medium shot"
        ]
        
        angle_images = []
        for i, angle_prompt in enumerate(angle_prompts):
            logger.info(f"Generating angle view {i+1}/2: {angle_prompt}")
            angle_image = self.flux2.generate_angle_view(
                prompt_image=original_image_without_background,
                prompt=angle_prompt,
                seed=request.seed + i  # Use different seeds for each angle
            )
            angle_images.append(angle_image)

        # 3. Remove background from both angle views
        angle_images_without_background = []
        for i, angle_image in enumerate(angle_images):
            logger.info(f"Removing background from angle view {i+1}/2")
            angle_no_bg = self.rmbg.remove_background(angle_image)
            angle_images_without_background.append(angle_no_bg)

        trellis_result: Optional[TrellisResult] = None

        # Resolve Trellis parameters from request
        trellis_params: TrellisParams = request.trellis_params

        # 4. Generate the 3D model with all 3 images (original + 2 angle views)
        trellis_result = self.trellis.generate(
            TrellisRequest(
                images=[
                    original_image_without_background,
                    angle_images_without_background[0],
                    angle_images_without_background[1],
                ],
                seed=request.seed,
                params=trellis_params,
            )
        )

        # Save generated files
        if self.settings.save_generated_files:
            from modules.utils import save_image, save_file_bytes
            
            timestamp = datetime.utcnow().strftime("%Y-%m-%d_%H-%M-%S")
            
            # Save input image
            save_image(image, "png", "image_input", timestamp)
            
            # Save both angle views
            save_image(angle_images[0], "png", "angle_view_1", timestamp)
            save_image(angle_images[1], "png", "angle_view_2", timestamp)
            
            # Save images without background
            save_image(original_image_without_background, "png", "image_input_no_bg", timestamp)
            save_image(angle_images_without_background[0], "png", "angle_view_1_no_bg", timestamp)
            save_image(angle_images_without_background[1], "png", "angle_view_2_no_bg", timestamp)
            
            # Save PLY file if available
            if trellis_result and trellis_result.ply_file:
                save_file_bytes(trellis_result.ply_file, "ply", "mesh", suffix=".ply")

        # Convert to PNG base64 for response (only if needed)
        image_edited_base64 = None
        image_without_background_base64 = None
        if self.settings.send_generated_files:
            # Send first angle view as the "edited" image for compatibility
            image_edited_base64 = to_png_base64(angle_images[0])
            image_without_background_base64 = to_png_base64(angle_images_without_background[0])

        t2 = time.time()
        generation_time = t2 - t1

        logger.info(f"Total generation time: {generation_time} seconds")
        # Clean the GPU memory
        self._clean_gpu_memory()

        response = GenerateResponse(
            generation_time=generation_time,
            ply_file_base64=trellis_result.ply_file if trellis_result else None,
            image_edited_file_base64=image_edited_base64
            if self.settings.send_generated_files
            else None,
            image_without_background_file_base64=image_without_background_base64
            if self.settings.send_generated_files
            else None,
        )
        return response
