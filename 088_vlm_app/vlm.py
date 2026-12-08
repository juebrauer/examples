"""Synchrones VLM-Backend. Keine Qt-Abhängigkeit, keine Kamera-/GUI-Logik."""
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import Callable

from PIL import Image

from config import VlmConfig


@dataclass(frozen=True)
class VlmResult:
    text: str
    elapsed: float
    tokens: int
    truncated: bool


class LiquidVlm:
    def __init__(self, config: VlmConfig):
        self.config = config
        self.model = None
        self.processor = None

    def load(self, status: Callable[[str], None]) -> str:
        # Erst im Worker importieren: Fenster und Kamera starten ohne Torch-Import.
        import torch
        from huggingface_hub import model_info, snapshot_download
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        device = self.config.device
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA angefordert, aber in diesem PyTorch nicht verfügbar.")
        self.device = device
        self.dtype = torch.float32
        if device.startswith("cuda"):
            with torch.cuda.device(device):
                self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        if self.config.model_path:
            model_path = Path(self.config.model_path).expanduser().resolve()
            if not model_path.is_dir():
                raise ValueError(f"Modellordner existiert nicht: {model_path}")
            revision = "lokaler Checkpoint"
        else:
            status("Modellrevision auf Hugging Face ermitteln …")
            revision = model_info(self.config.model_id, revision=self.config.revision).sha
            status(f"Download / Cache prüfen ({revision[:12]}) … Fortschritt im Terminal")
            model_path = snapshot_download(
                self.config.model_id,
                revision=revision,
                cache_dir=str(self.config.cache_dir),
                allow_patterns=["*.json", "*.py", "*.jinja", "*.safetensors", "LICENSE"],
            )
        status(f"Prozessor und Modell auf {device} laden …")
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True,
            dtype=self.dtype, device_map={"": device}, attn_implementation="sdpa",
        )
        self.model.eval()
        return f"{self.config.model_id} · {device} · {self.dtype} · {revision}"

    def describe(self, image: Image.Image, task: str, cancel: Event) -> VlmResult:
        if self.model is None or self.processor is None:
            raise RuntimeError("Modell ist noch nicht geladen.")
        if not task.strip():
            raise ValueError("Bitte eine Aufgabe eingeben.")
        if cancel.is_set():
            raise InterruptedError("Analyse abgebrochen.")
        from transformers import StoppingCriteria, StoppingCriteriaList

        class CancelGeneration(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return cancel.is_set()

        torch = self.torch
        image = image.convert("RGB")
        image.thumbnail((self.config.max_image_size, self.config.max_image_size))
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": task.strip()},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False,
            tokenize=True, return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        inputs = {key: value.to(dtype=self.dtype) if torch.is_floating_point(value) else value
                  for key, value in inputs.items()}
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)
        start = perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=True, temperature=0.1, top_k=50,
                top_p=1.0, min_p=0.0, repetition_penalty=1.1,
                max_new_tokens=self.config.max_new_tokens,
                stopping_criteria=StoppingCriteriaList([CancelGeneration()]),
            )
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)
        if cancel.is_set():
            raise InterruptedError("Analyse abgebrochen.")
        tokens = output[0, inputs["input_ids"].shape[1]:]
        text = self.processor.decode(tokens, skip_special_tokens=True).strip()
        if "</think>" in text:
            text = text.split("</think>", 1)[1].strip()
        return VlmResult(text, perf_counter() - start, tokens.numel(),
                         tokens.numel() >= self.config.max_new_tokens)

