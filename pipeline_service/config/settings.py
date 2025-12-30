from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings

config_dir = Path(__file__).parent

class Settings(BaseSettings):
    api_title: str = "3D Generation pipeline Service"

    # API settings
    host: str = "0.0.0.0"
    port: int = 10006

    # GPU settings
    flux_gpu: int = Field(default=0, env="FLUX_GPU")
    trellis_gpu: int = Field(default=0, env="TRELLIS_GPU")
    flux_dtype: str = Field(default="bf16", env="FLUX_DTYPE", description="Flux2 uses bfloat16 by default")

    # Hugging Face settings
    hf_token: Optional[str] = Field(default=None, env="HF_TOKEN")

    # Generated files settings
    save_generated_files: bool = Field(default=True, env="SAVE_GENERATED_FILES")
    send_generated_files: bool = Field(default=False, env="SEND_GENERATED_FILES")
    output_dir: Path = Field(default=Path("generated_outputs"), env="OUTPUT_DIR")

    # Trellis settings
    trellis_model_id: str = Field(default="jetx/trellis-image-large", env="TRELLIS_MODEL_ID")
    trellis_sparse_structure_steps: int = Field(default=8, env="TRELLIS_SPARSE_STRUCTURE_STEPS")
    trellis_sparse_structure_cfg_strength: float = Field(default=6.0, env="TRELLIS_SPARSE_STRUCTURE_CFG_STRENGTH")
    trellis_slat_steps: int = Field(default=20, env="TRELLIS_SLAT_STEPS")
    trellis_slat_cfg_strength: float = Field(default=2.6, env="TRELLIS_SLAT_CFG_STRENGTH")
    trellis_num_oversamples: int = Field(default=3, env="TRELLIS_NUM_OVERSAMPLES")
    compression: bool = Field(default=False, env="COMPRESSION")

    # Flux2 settings (using PiFlux2Pipeline with 4-bit quantization, optimized for quality)
    flux_model_path: str = Field(default="diffusers/FLUX.2-dev-bnb-4bit", env="FLUX_MODEL_PATH")
    flux_piflow_adapter_repo: str = Field(default="Lakonik/pi-FLUX.2", env="FLUX_PIFLOW_ADAPTER_REPO")
    flux_piflow_adapter_subfolder: str = Field(default="gmflux2_k8_piid_4step", env="FLUX_PIFLOW_ADAPTER_SUBFOLDER")
    flux_height: int = Field(default=1024, env="FLUX_HEIGHT")
    flux_width: int = Field(default=1024, env="FLUX_WIDTH")
    flux_num_inference_steps: int = Field(default=4, env="FLUX_NUM_INFERENCE_STEPS", description="PiFlow uses 4 steps")
    flux_guidance_scale: float = Field(default=2.5, env="FLUX_GUIDANCE_SCALE", description="Guidance scale for PiFlow")

    enable_first_block_cache: bool = Field(default=True, env="ENABLE_FIRST_BLOCK_CACHE")

    # Background removal settings
    background_removal_model_id: str = Field(default="mohantesting/remove_background", env="BACKGROUND_REMOVAL_MODEL_ID")
    input_image_size: tuple[int, int] = Field(default=(1024, 1024), env="INPUT_IMAGE_SIZE") # (height, width)
    output_image_size: tuple[int, int] = Field(default=(518, 518), env="OUTPUT_IMAGE_SIZE") # (height, width)
    padding_percentage: float = Field(default=0.2, env="PADDING_PERCENTAGE")
    limit_padding: bool = Field(default=True, env="LIMIT_PADDING")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

__all__ = ["Settings", "settings"]

