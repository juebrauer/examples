"""Gemeinsame Konfiguration, unabhängig von Qt und Transformers."""
from dataclasses import dataclass
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class VlmConfig:
    model_id: str = "LiquidAI/LFM3-VL-2B"
    revision: str = "main"
    model_path: str | None = None
    cache_dir: Path = APP_DIR / ".cache" / "huggingface"
    device: str = "auto"
    max_image_size: int = 640
    max_new_tokens: int = 256
