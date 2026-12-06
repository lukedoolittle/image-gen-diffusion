"""Sampling on a PyTorch latent diffusion pipeline.

Diffusers owns the checkpoint layout and the sampler. The tensors, the UNet,
and the random generator are PyTorch. Weights stay on disk until the first
sample, then one pipeline is kept in memory.
"""

from __future__ import annotations

import importlib.util
import secrets
import threading
import time
from dataclasses import dataclass

from PIL import Image

from proxyfirefly.errors import UserError
from proxyfirefly.paths import project_root
from proxyfirefly.presets import (
    SCHEDULERS,
    compose_prompt,
    model_id,
    resolve_negative,
    resolve_size,
)


@dataclass
class GenerateRequest:
    mode: str
    prompt: str
    negative_prompt: str
    model: str
    style: str
    aspect: str
    width: int | None
    height: int | None
    steps: int
    guidance: float
    seed: int | None
    strength: float
    scheduler: str
    lora: str | None
    init_image: Image.Image | None


@dataclass
class Generation:
    image: Image.Image
    seed: int
    width: int
    height: int
    model: str
    mode: str
    prompt: str
    composed_prompt: str
    negative_prompt: str
    style: str
    steps: int
    guidance: float
    strength: float | None
    scheduler: str
    lora: str | None
    elapsed_ms: int


class Engine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.loaded_key: str | None = None
        self.loaded_lora: str | None = None
        self.scheduler_name: str | None = None
        self._pipe = None
        self._img_pipe = None

    def status(self) -> dict:
        ready, detail = dependencies_available()
        device = None
        if ready:
            import torch

            device = pick_device(torch)
        with self._lock:
            loaded = self.loaded_key
            lora = self.loaded_lora
        return {
            "torch": _installed("torch"),
            "diffusers": _installed("diffusers"),
            "device": device,
            "loaded_model": loaded,
            "loaded_lora": lora,
            "detail": detail,
        }

    def generate(self, request: GenerateRequest) -> Generation:
        ready, detail = dependencies_available()
        if not ready:
            raise UserError(detail, status_code=503)
        if request.scheduler not in SCHEDULERS:
            raise UserError(f"Unknown scheduler '{request.scheduler}'.")
        if request.mode not in {"text", "image"}:
            raise UserError("Mode must be text or image.")
        if request.mode == "image" and request.init_image is None:
            raise UserError("Remix needs a starting image.")
        composed = compose_prompt(request.prompt, request.style)
        negative = resolve_negative(request.negative_prompt)
        width, height = resolve_size(request.model, request.aspect, request.width, request.height)
        seed = request.seed if request.seed is not None else secrets.randbelow(2**31 - 1)
        started = time.perf_counter()
        with self._lock:
            import torch

            self._ensure_pipeline(request.model, request.scheduler, torch)
            self._ensure_lora(request.lora)
            image = self._sample(
                request,
                composed,
                negative,
                width,
                height,
                seed,
                torch,
            )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return Generation(
            image=image,
            seed=seed,
            width=width,
            height=height,
            model=request.model,
            mode=request.mode,
            prompt=request.prompt.strip(),
            composed_prompt=composed,
            negative_prompt=negative,
            style=request.style,
            steps=request.steps,
            guidance=request.guidance,
            strength=request.strength if request.mode == "image" else None,
            scheduler=request.scheduler,
            lora=request.lora,
            elapsed_ms=elapsed_ms,
        )

    def _ensure_pipeline(self, key: str, scheduler: str, torch) -> None:
        if self._pipe is None or self.loaded_key != key:
            self._drop()
            device = pick_device(torch)
            dtype = torch.float16 if device == "cuda" else torch.float32
            checkpoint = model_id(key)
            try:
                from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image

                kwargs = {"torch_dtype": dtype, "use_safetensors": True}
                if dtype == torch.float16:
                    try:
                        pipe = AutoPipelineForText2Image.from_pretrained(checkpoint, variant="fp16", **kwargs)
                    except Exception:
                        pipe = AutoPipelineForText2Image.from_pretrained(checkpoint, **kwargs)
                else:
                    pipe = AutoPipelineForText2Image.from_pretrained(checkpoint, **kwargs)
                pipe = pipe.to(device)
            except UserError:
                raise
            except Exception as exc:
                message = str(exc)
                if "out of memory" in message.lower():
                    message = "The GPU ran out of memory while loading the model. Try SD 1.5, or close other GPU apps."
                raise UserError(
                    f"Could not load {checkpoint}. The first sample downloads it from Hugging Face. {message}",
                    status_code=503,
                ) from exc
            if device == "cpu":
                pipe.enable_attention_slicing()
                if hasattr(pipe, "enable_vae_slicing"):
                    pipe.enable_vae_slicing()
            pipe.set_progress_bar_config(disable=True)
            self._pipe = pipe
            self._img_pipe = AutoPipelineForImage2Image.from_pipe(pipe)
            self.loaded_key = key
            self.loaded_lora = None
            self.scheduler_name = None
        if self.scheduler_name != scheduler:
            self._apply_scheduler(scheduler)

    def _apply_scheduler(self, name: str) -> None:
        from diffusers import DDIMScheduler, DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler

        classes = {
            "euler_a": EulerAncestralDiscreteScheduler,
            "dpm": DPMSolverMultistepScheduler,
            "ddim": DDIMScheduler,
        }
        kwargs = {"use_karras_sigmas": True} if name == "dpm" else {}
        scheduler = classes[name].from_config(self._pipe.scheduler.config, **kwargs)
        self._pipe.scheduler = scheduler
        self._img_pipe.scheduler = scheduler
        self.scheduler_name = name

    def _ensure_lora(self, name: str | None) -> None:
        if name == self.loaded_lora:
            return
        if self.loaded_lora:
            self._pipe.unload_lora_weights()
            self.loaded_lora = None
        if not name:
            return
        directory = project_root() / "outputs" / "lora" / name
        weights = directory / "pytorch_lora_weights.safetensors"
        if not weights.is_file():
            raise UserError(f"No saved adapter named '{name}'. Train one, then it shows up here.")
        meta_path = directory / "adapter.json"
        if meta_path.is_file():
            import json

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("model") and meta["model"] != self.loaded_key:
                raise UserError(
                    f"Adapter '{name}' was trained on {meta['model']}. Switch the base model to match it."
                )
        self._pipe.load_lora_weights(str(directory))
        self.loaded_lora = name

    def _sample(self, request, composed, negative, width, height, seed, torch) -> Image.Image:
        device = pick_device(torch)
        try:
            generator = torch.Generator(device=device).manual_seed(seed)
        except RuntimeError:
            generator = torch.Generator().manual_seed(seed)
        shared = {
            "prompt": composed,
            "negative_prompt": negative,
            "num_inference_steps": request.steps,
            "guidance_scale": request.guidance,
            "generator": generator,
        }
        if request.mode == "text":
            result = self._pipe(width=width, height=height, **shared)
        else:
            init = request.init_image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            result = self._img_pipe(image=init, strength=request.strength, **shared)
        return result.images[0]

    def _drop(self) -> None:
        self._pipe = None
        self._img_pipe = None
        self.loaded_key = None
        self.loaded_lora = None
        self.scheduler_name = None


def dependencies_available() -> tuple[bool, str]:
    missing = [name for name in ("torch", "diffusers") if not _installed(name)]
    if missing:
        joined = " and ".join(missing)
        return False, (
            f"Missing {joined}. From the project folder: python -m pip install -e \"./backend\""
        )
    return True, "PyTorch is installed. The first sample downloads the base weights."


def pick_device(torch) -> str:
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _installed(name: str) -> bool:
    return importlib.util.find_spec(name) is not None
