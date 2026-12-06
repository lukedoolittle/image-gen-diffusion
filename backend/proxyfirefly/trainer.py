"""LoRA fine-tuning on a frozen PyTorch latent diffusion model.

This does not run until you ask it to. The loop is the standard noise-prediction
objective: corrupt a VAE latent, ask the UNet to name the noise, and take a
mean-squared step on a low-rank update of the attention projections.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image

from proxyfirefly.dataset import inspect_dataset
from proxyfirefly.errors import UserError
from proxyfirefly.paths import project_root
from proxyfirefly.presets import model_id
from proxyfirefly.train_config import TrainConfig


def run_training(config: TrainConfig, dataset_dir: Path) -> Path:
    import torch
    from accelerate import Accelerator
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    report = inspect_dataset(dataset_dir)
    if not report.ok:
        detail = report.error or "Dataset is not ready."
        raise UserError(detail)

    config = config.normalized()
    checkpoint = model_id(config.model)
    resolution = int(config.resolution)
    device_kind = _device_kind(torch)
    precision = config.mixed_precision if device_kind == "cuda" else "no"
    if precision != config.mixed_precision:
        print(f"Mixed precision {config.mixed_precision} stays on CUDA. This machine trains in float32.")

    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        mixed_precision=precision,
    )
    if accelerator.is_main_process:
        print(f"Loading {checkpoint} on {device_kind}. First run downloads the weights.")

    torch.manual_seed(config.seed)
    noise_scheduler = DDPMScheduler.from_pretrained(checkpoint, subfolder="scheduler")
    vae = AutoencoderKL.from_pretrained(checkpoint, subfolder="vae")

    if config.model == "sdxl":
        tokenizers = [
            CLIPTokenizer.from_pretrained(checkpoint, subfolder="tokenizer"),
            CLIPTokenizer.from_pretrained(checkpoint, subfolder="tokenizer_2"),
        ]
        text_encoders = [
            CLIPTextModel.from_pretrained(checkpoint, subfolder="text_encoder"),
            CLIPTextModelWithProjection.from_pretrained(checkpoint, subfolder="text_encoder_2"),
        ]
    else:
        tokenizers = [CLIPTokenizer.from_pretrained(checkpoint, subfolder="tokenizer")]
        text_encoders = [CLIPTextModel.from_pretrained(checkpoint, subfolder="text_encoder")]

    unet = UNet2DConditionModel.from_pretrained(checkpoint, subfolder="unet")
    vae.requires_grad_(False)
    vae.eval()
    for encoder in text_encoders:
        encoder.requires_grad_(False)
        encoder.eval()
    unet.requires_grad_(False)

    cache_device = accelerator.device
    vae.to(cache_device, dtype=torch.float32)
    for encoder in text_encoders:
        encoder.to(cache_device, dtype=torch.float32)

    records, uncond = _cache_examples(
        report,
        resolution,
        config.model,
        vae,
        tokenizers,
        text_encoders,
        cache_device,
        torch,
    )
    del vae, text_encoders, tokenizers
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    unet.add_adapter(
        LoraConfig(
            r=config.rank,
            lora_alpha=int(config.lora_alpha),
            init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
    )
    if config.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    trainable = [parameter for parameter in unet.parameters() if parameter.requires_grad]
    if not trainable:
        raise UserError("LoRA attached no trainable parameters. The UNet attention names may have changed.")
    if accelerator.is_main_process:
        count = sum(parameter.numel() for parameter in trainable)
        print(f"Trainable LoRA parameters: {count:,} of {sum(p.numel() for p in unet.parameters()):,}")

    dataset = _TensorCache(records, flip=config.flip, torch=torch)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=_collate,
    )
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate, betas=(0.9, 0.999), weight_decay=1e-2)
    updates = max(1, math.ceil(len(loader) / config.gradient_accumulation_steps) * config.epochs)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates)
    unet, optimizer, loader, lr_scheduler = accelerator.prepare(unet, optimizer, loader, lr_scheduler)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    output_dir = project_root() / "outputs" / "lora" / config.output_name
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    for epoch in range(config.epochs):
        for batch in loader:
            with accelerator.accumulate(unet):
                latents = batch["latent"].to(dtype=weight_dtype)
                embeds = batch["embed"].to(dtype=weight_dtype)
                pooled = batch.get("pooled")
                time_ids = batch.get("time_ids")
                if pooled is not None:
                    pooled = pooled.to(dtype=weight_dtype)
                if time_ids is not None:
                    time_ids = time_ids.to(dtype=weight_dtype)
                embeds, pooled = _maybe_drop_captions(
                    embeds,
                    pooled,
                    uncond,
                    config.caption_dropout,
                    weight_dtype,
                    accelerator.device,
                    torch,
                )
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=latents.device,
                    dtype=torch.long,
                )
                # x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
                noisy = noise_scheduler.add_noise(latents, noise, timesteps)
                if config.model == "sdxl":
                    prediction = unet(
                        noisy,
                        timesteps,
                        embeds,
                        added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
                    ).sample
                else:
                    prediction = unet(noisy, timesteps, embeds).sample
                if noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    target = noise
                loss = torch.nn.functional.mse_loss(prediction.float(), target.float(), reduction="mean")
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), config.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if accelerator.sync_gradients:
                global_step += 1
                if accelerator.is_main_process and global_step % 10 == 0:
                    print(f"epoch {epoch + 1} step {global_step} loss {loss.detach().float().item():.4f}")
        if (
            config.save_every_epochs
            and (epoch + 1) % config.save_every_epochs == 0
            and accelerator.is_main_process
        ):
            _save_lora(
                accelerator.unwrap_model(unet),
                output_dir / f"epoch-{epoch + 1}",
                config,
                checkpoint,
                convert_state_dict_to_diffusers,
                get_peft_model_state_dict,
            )

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        _save_lora(
            accelerator.unwrap_model(unet),
            output_dir,
            config,
            checkpoint,
            convert_state_dict_to_diffusers,
            get_peft_model_state_dict,
        )
        print(f"Saved LoRA to {output_dir}")
    return output_dir


def _device_kind(torch) -> str:
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _cache_examples(report, resolution, family, vae, tokenizers, text_encoders, device, torch):
    records = []
    uncond_embed, uncond_pooled = _encode_caption("", family, tokenizers, text_encoders, device, torch)
    for sample in report.samples:
        with Image.open(sample.path) as image:
            cropped, original_size, crop = _cover_crop(image, resolution)
        pixel = _to_tensor(cropped, torch).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            latent = vae.encode(pixel).latent_dist.sample() * vae.config.scaling_factor
        embed, pooled = _encode_caption(sample.caption, family, tokenizers, text_encoders, device, torch)
        record = {
            "latent": latent.detach().to(dtype=torch.float32, device="cpu").squeeze(0),
            "embed": embed.detach().to(dtype=torch.float32, device="cpu").squeeze(0),
        }
        if family == "sdxl":
            record["pooled"] = pooled.detach().to(dtype=torch.float32, device="cpu").squeeze(0)
            record["time_ids"] = torch.tensor(
                [*original_size, *crop, resolution, resolution],
                dtype=torch.float32,
            )
        records.append(record)
    uncond = {
        "embed": uncond_embed.detach().to(dtype=torch.float32, device="cpu").squeeze(0),
    }
    if uncond_pooled is not None:
        uncond["pooled"] = uncond_pooled.detach().to(dtype=torch.float32, device="cpu").squeeze(0)
    return records, uncond


def _encode_caption(caption, family, tokenizers, text_encoders, device, torch):
    """Return (sequence embeddings, pooled embedding or None).

    SDXL reads the penultimate hidden state of both CLIP encoders and
    concatenates them. The pooled vector is the projection on the second
    encoder only. That vector, plus the size/crop time ids, is SDXL's extra
    conditioning. SD 1.5 has one encoder and no pooled vector.
    """
    sequences = []
    pooled = None
    for index, (tokenizer, encoder) in enumerate(zip(tokenizers, text_encoders)):
        tokens = tokenizer(
            caption,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            output = encoder(tokens.input_ids.to(device), output_hidden_states=True)
        if family == "sdxl":
            # Penultimate layer of each encoder. The pooled vector is only the
            # projected output of the second encoder (output[0] on that model).
            sequences.append(output.hidden_states[-2])
            if index == len(text_encoders) - 1:
                pooled = output[0]
        else:
            sequences.append(output[0])
    embed = torch.cat(sequences, dim=-1) if family == "sdxl" else sequences[0]
    return embed, pooled


def _cover_crop(image: Image.Image, resolution: int):
    image = image.convert("RGB")
    orig_w, orig_h = image.size
    scale = resolution / min(orig_w, orig_h)
    resized_w = max(resolution, round(orig_w * scale))
    resized_h = max(resolution, round(orig_h * scale))
    resized = image.resize((resized_w, resized_h), Image.Resampling.LANCZOS)
    left = (resized_w - resolution) // 2
    top = (resized_h - resolution) // 2
    cropped = resized.crop((left, top, left + resolution, top + resolution))
    return cropped, (orig_h, orig_w), (top, left)


def _to_tensor(image: Image.Image, torch):
    import numpy as np

    array = np.asarray(image, dtype="float32")
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return tensor / 127.5 - 1.0


def _maybe_drop_captions(embeds, pooled, uncond, rate, dtype, device, torch):
    if rate <= 0:
        return embeds, pooled
    drop = torch.rand(embeds.shape[0], device=embeds.device) < rate
    if not bool(drop.any()):
        return embeds, pooled
    blank = uncond["embed"].to(device=device, dtype=dtype).unsqueeze(0).expand(embeds.shape[0], -1, -1)
    embeds = torch.where(drop.view(-1, 1, 1), blank, embeds)
    if pooled is not None and "pooled" in uncond:
        blank_pooled = uncond["pooled"].to(device=device, dtype=dtype).unsqueeze(0).expand(pooled.shape[0], -1)
        pooled = torch.where(drop.view(-1, 1), blank_pooled, pooled)
    return embeds, pooled


class _TensorCache:
    def __init__(self, records, flip: bool, torch):
        self.records = records
        self.flip = flip
        self.torch = torch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        torch = self.torch
        record = self.records[index]
        latent = record["latent"]
        if self.flip and torch.rand(1).item() < 0.5:
            latent = torch.flip(latent, dims=[-1])
        item = {"latent": latent, "embed": record["embed"]}
        if "pooled" in record:
            item["pooled"] = record["pooled"]
            item["time_ids"] = record["time_ids"]
        return item


def _collate(examples: list[dict]) -> dict:
    import torch

    batch = {
        "latent": torch.stack([item["latent"] for item in examples]),
        "embed": torch.stack([item["embed"] for item in examples]),
    }
    if "pooled" in examples[0]:
        batch["pooled"] = torch.stack([item["pooled"] for item in examples])
        batch["time_ids"] = torch.stack([item["time_ids"] for item in examples])
    return batch


def _save_lora(unet, output_dir: Path, config: TrainConfig, checkpoint: str, convert, peft_state) -> None:
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

    output_dir.mkdir(parents=True, exist_ok=True)
    state = convert(peft_state(unet))
    saver = StableDiffusionXLPipeline if config.model == "sdxl" else StableDiffusionPipeline
    saver.save_lora_weights(output_dir, unet_lora_layers=state, safe_serialization=True)
    meta = {
        "model": config.model,
        "checkpoint": checkpoint,
        "rank": config.rank,
        "lora_alpha": config.lora_alpha,
        "resolution": config.resolution,
        "dataset": config.dataset,
    }
    (output_dir / "adapter.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
