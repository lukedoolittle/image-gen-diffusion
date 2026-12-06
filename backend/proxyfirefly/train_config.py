"""YAML config for a LoRA run. Nothing here starts training."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

from proxyfirefly.errors import UserError
from proxyfirefly.presets import MODELS

PRECISION = ("no", "fp16", "bf16")


@dataclass
class TrainConfig:
    model: str = "sd15"
    dataset: str = "data/example-dataset"
    output_name: str = "my-style"
    resolution: int | None = None
    rank: int = 8
    lora_alpha: int | None = None
    learning_rate: float = 1e-4
    epochs: int = 10
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    mixed_precision: str = "fp16"
    seed: int = 17
    gradient_checkpointing: bool = True
    flip: bool = True
    caption_dropout: float = 0.1
    max_grad_norm: float = 1.0
    save_every_epochs: int = 0

    def normalized(self) -> TrainConfig:
        if self.model not in MODELS:
            raise UserError(f"Unknown model '{self.model}'. Use sdxl or sd15.")
        if not _safe_name(self.output_name):
            raise UserError("output_name must be letters, numbers, hyphens, or underscores.")
        if self.rank < 1 or self.rank > 128:
            raise UserError("rank must be between 1 and 128.")
        if self.learning_rate <= 0 or self.learning_rate > 1e-2:
            raise UserError("learning_rate must be between 0 and 0.01.")
        if self.epochs < 1 or self.epochs > 200:
            raise UserError("epochs must be between 1 and 200.")
        if self.batch_size < 1 or self.batch_size > 8:
            raise UserError("batch_size must be between 1 and 8.")
        if self.gradient_accumulation_steps < 1 or self.gradient_accumulation_steps > 64:
            raise UserError("gradient_accumulation_steps must be between 1 and 64.")
        if self.mixed_precision not in PRECISION:
            raise UserError("mixed_precision must be no, fp16, or bf16.")
        if not 0 <= self.caption_dropout <= 0.5:
            raise UserError("caption_dropout must be between 0 and 0.5.")
        if self.max_grad_norm <= 0:
            raise UserError("max_grad_norm must be positive.")
        resolution = self.resolution
        if resolution is None:
            resolution = int(MODELS[self.model]["default_resolution"])
        if resolution < 256 or resolution > 1536 or resolution % 8 != 0:
            raise UserError("resolution must be a multiple of 8 between 256 and 1536.")
        alpha = self.lora_alpha if self.lora_alpha is not None else self.rank
        if alpha < 1 or alpha > 256:
            raise UserError("lora_alpha must be between 1 and 256.")
        return TrainConfig(
            model=self.model,
            dataset=self.dataset,
            output_name=self.output_name,
            resolution=resolution,
            rank=self.rank,
            lora_alpha=alpha,
            learning_rate=float(self.learning_rate),
            epochs=int(self.epochs),
            batch_size=int(self.batch_size),
            gradient_accumulation_steps=int(self.gradient_accumulation_steps),
            mixed_precision=self.mixed_precision,
            seed=int(self.seed),
            gradient_checkpointing=bool(self.gradient_checkpointing),
            flip=bool(self.flip),
            caption_dropout=float(self.caption_dropout),
            max_grad_norm=float(self.max_grad_norm),
            save_every_epochs=int(self.save_every_epochs),
        )

    def to_dict(self) -> dict:
        return asdict(self.normalized())


def load_config(path: Path) -> TrainConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise UserError(f"{path.name} must be a YAML mapping.")
    known = {item.name for item in fields(TrainConfig)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise UserError(f"Unknown config keys: {', '.join(unknown)}")
    return TrainConfig(**raw).normalized()


def dump_config(config: TrainConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")


def train_command(config_path: str = "configs/local-lora.yaml") -> str:
    return f"python -m proxyfirefly train run --config {config_path}"


def _safe_name(name: str) -> bool:
    if not name or len(name) > 48:
        return False
    return name[0].isalnum() and all(character.isalnum() or character in "-_" for character in name)
