"""Local HTTP API in front of the PyTorch sampler. It binds to localhost."""

from __future__ import annotations

import json
import re
import secrets
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError

from proxyfirefly.dataset import inspect_dataset
from proxyfirefly.engine import Engine, GenerateRequest
from proxyfirefly.errors import UserError
from proxyfirefly.paths import project_root, relative_to_root, resolve_inside
from proxyfirefly.presets import public_presets
from proxyfirefly.train_config import TrainConfig, dump_config, train_command

IMAGE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,80}")
MAX_UPLOAD = 12 * 1024 * 1024


class TrainBody(BaseModel):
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


class DatasetBody(BaseModel):
    path: str = Field(min_length=1, max_length=300)


def create_app(engine: Engine | None = None, root: Path | None = None) -> FastAPI:
    app = FastAPI(title="ProxyFirefly", version="0.1.0")
    app.state.engine = engine or Engine()
    app.state.root = root or project_root()

    @app.get("/health")
    def health() -> dict:
        body = app.state.engine.status()
        body["ok"] = True
        return body

    @app.get("/presets")
    def presets() -> dict:
        return public_presets()

    @app.get("/gallery")
    def gallery() -> dict:
        folder = app.state.root / "outputs" / "images"
        items = []
        if folder.is_dir():
            files = sorted(folder.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
            for path in files[:60]:
                try:
                    item = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                image_id = item.get("id")
                if not isinstance(image_id, str) or not IMAGE_ID.fullmatch(image_id):
                    continue
                item["image_url"] = f"/outputs/{image_id}.png"
                items.append(item)
        return {"items": items}

    @app.get("/loras")
    def loras() -> dict:
        folder = app.state.root / "outputs" / "lora"
        items = []
        if folder.is_dir():
            for meta_path in sorted(folder.glob("*/adapter.json")):
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                name = meta_path.parent.name
                if not IMAGE_ID.fullmatch(name):
                    continue
                weights = meta_path.parent / "pytorch_lora_weights.safetensors"
                if not weights.is_file():
                    continue
                items.append(
                    {
                        "name": name,
                        "model": meta.get("model"),
                        "resolution": meta.get("resolution"),
                        "rank": meta.get("rank"),
                    }
                )
        return {"items": items}

    @app.get("/outputs/{image_id}.png")
    def output_image(image_id: str):
        if not IMAGE_ID.fullmatch(image_id):
            raise HTTPException(status_code=404, detail="Image not found.")
        path = (app.state.root / "outputs" / "images" / f"{image_id}.png").resolve()
        images = (app.state.root / "outputs" / "images").resolve()
        if path.parent != images or not path.is_file():
            raise HTTPException(status_code=404, detail="Image not found.")
        return FileResponse(path, media_type="image/png")

    @app.post("/dataset/validate")
    def validate_dataset(body: DatasetBody) -> dict:
        try:
            folder = resolve_inside(app.state.root, body.path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        report = inspect_dataset(folder)
        payload = report.public()
        payload["path"] = body.path.strip()
        return payload

    @app.post("/train/config")
    def write_train_config(body: TrainBody) -> dict:
        try:
            folder = resolve_inside(app.state.root, body.dataset)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            config = TrainConfig(**body.model_dump()).normalized()
        except UserError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        config.dataset = relative_to_root(folder, app.state.root)
        destination = app.state.root / "configs" / "local-lora.yaml"
        dump_config(config, destination)
        report = inspect_dataset(folder).public()
        return {
            "config_path": "configs/local-lora.yaml",
            "command": train_command("configs/local-lora.yaml"),
            "output_dir": f"outputs/lora/{config.output_name}",
            "report": report,
        }

    @app.post("/generate")
    async def generate(
        mode: str = Form(...),
        prompt: str = Form(""),
        negative_prompt: str = Form(""),
        model: str = Form("sdxl"),
        style: str = Form("none"),
        aspect: str = Form("square"),
        steps: int = Form(30),
        guidance: float = Form(7.0),
        strength: float = Form(0.55),
        scheduler: str = Form("euler_a"),
        seed: str = Form(""),
        lora: str = Form(""),
        image: UploadFile | None = File(None),
    ) -> dict:
        init = None
        if image is not None and image.filename:
            payload = await image.read(MAX_UPLOAD + 1)
            if len(payload) > MAX_UPLOAD:
                raise HTTPException(status_code=413, detail="Image must be 12 MB or smaller.")
            try:
                with Image.open(BytesIO(payload)) as opened:
                    opened.load()
                    init = opened.convert("RGB")
            except UnidentifiedImageError as exc:
                raise HTTPException(status_code=400, detail="That file is not an image the studio can read.") from exc
        parsed_seed = None
        if seed.strip():
            try:
                parsed_seed = int(seed)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Seed must be a whole number.") from exc
            if parsed_seed < 0 or parsed_seed > 2**31 - 1:
                raise HTTPException(status_code=400, detail="Seed must be between 0 and 2147483647.")
        request = GenerateRequest(
            mode=mode,
            prompt=prompt,
            negative_prompt=negative_prompt,
            model=model,
            style=style,
            aspect=aspect,
            width=None,
            height=None,
            steps=steps,
            guidance=guidance,
            seed=parsed_seed,
            strength=strength,
            scheduler=scheduler,
            lora=lora.strip() or None,
            init_image=init,
        )
        _check_ranges(request)
        if request.mode == "image" and init is None:
            raise HTTPException(status_code=400, detail="Remix needs a starting image.")
        try:
            result = app.state.engine.generate(request)
        except UserError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        image_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        folder = app.state.root / "outputs" / "images"
        folder.mkdir(parents=True, exist_ok=True)
        result.image.save(folder / f"{image_id}.png", format="PNG")
        record = {
            "id": image_id,
            "seed": result.seed,
            "width": result.width,
            "height": result.height,
            "model": result.model,
            "mode": result.mode,
            "prompt": result.prompt,
            "composed_prompt": result.composed_prompt,
            "negative_prompt": result.negative_prompt,
            "style": result.style,
            "steps": result.steps,
            "guidance": result.guidance,
            "strength": result.strength,
            "scheduler": result.scheduler,
            "lora": result.lora,
            "elapsed_ms": result.elapsed_ms,
        }
        (folder / f"{image_id}.json").write_text(json.dumps(record), encoding="utf-8")
        record["image_url"] = f"/outputs/{image_id}.png"
        return record

    return app


def _check_ranges(request: GenerateRequest) -> None:
    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="Write a prompt first.")
    if len(request.prompt) > 2000 or len(request.negative_prompt) > 2000:
        raise HTTPException(status_code=400, detail="Keep prompts under 2000 characters.")
    if request.steps < 1 or request.steps > 60:
        raise HTTPException(status_code=400, detail="Steps must be between 1 and 60.")
    if request.guidance < 1 or request.guidance > 20:
        raise HTTPException(status_code=400, detail="Guidance must be between 1 and 20.")
    if request.strength < 0.05 or request.strength > 1:
        raise HTTPException(status_code=400, detail="Strength must be between 0.05 and 1.")
    if request.lora and not IMAGE_ID.fullmatch(request.lora):
        raise HTTPException(status_code=400, detail="Unknown adapter name.")
