from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from proxyfirefly.api import create_app
from proxyfirefly.engine import Generation


class FakeEngine:
    def status(self):
        return {
            "torch": True,
            "diffusers": True,
            "device": "cpu",
            "loaded_model": None,
            "loaded_lora": None,
            "detail": "ready",
        }

    def generate(self, request):
        return Generation(
            image=Image.new("RGB", (64, 48), (220, 110, 60)),
            seed=request.seed if request.seed is not None else 7,
            width=64,
            height=48,
            model=request.model,
            mode=request.mode,
            prompt=request.prompt.strip(),
            composed_prompt=request.prompt.strip(),
            negative_prompt=request.negative_prompt,
            style=request.style,
            steps=request.steps,
            guidance=request.guidance,
            strength=request.strength if request.mode == "image" else None,
            scheduler=request.scheduler,
            lora=request.lora,
            elapsed_ms=12,
        )


def _client(tmp_path: Path) -> TestClient:
    (tmp_path / "package.json").write_text("{}", encoding="utf-8")
    return TestClient(create_app(engine=FakeEngine(), root=tmp_path))


def test_real_runtime_sees_pytorch_without_loading_weights():
    from proxyfirefly.engine import Engine

    status = Engine().status()
    assert status["torch"] is True
    assert status["diffusers"] is True
    assert status["device"] == "cpu"
    assert status["loaded_model"] is None


def test_health_reports_pytorch():
    client = TestClient(create_app(engine=FakeEngine()))
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["torch"] is True
    assert body["device"] == "cpu"


def test_generate_text_writes_a_png(tmp_path):
    client = _client(tmp_path)
    response = client.post(
        "/generate",
        data={"mode": "text", "prompt": "an ember bowl", "model": "sd15", "seed": "11"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["seed"] == 11
    image = tmp_path / "outputs" / "images" / f"{body['id']}.png"
    assert image.is_file()
    assert client.get(body["image_url"]).status_code == 200


def test_remix_requires_an_image(tmp_path):
    client = _client(tmp_path)
    response = client.post("/generate", data={"mode": "image", "prompt": "redraw it"})
    assert response.status_code == 400


def test_empty_prompt_is_rejected(tmp_path):
    client = _client(tmp_path)
    response = client.post("/generate", data={"mode": "text", "prompt": "   "})
    assert response.status_code == 400


def test_dataset_path_cannot_escape(tmp_path):
    client = _client(tmp_path)
    response = client.post("/dataset/validate", json={"path": "../secrets"})
    assert response.status_code == 400


def test_validate_example_shape(tmp_path):
    folder = tmp_path / "data" / "bowls"
    folder.mkdir(parents=True)
    Image.new("RGB", (96, 96), (180, 70, 40)).save(folder / "bowl.png")
    (folder / "bowl.txt").write_text("an ember bowl", encoding="utf-8")
    client = _client(tmp_path)
    response = client.post("/dataset/validate", json={"path": "data/bowls"})
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["captions"] == 1


def test_train_config_is_written_inside_the_project(tmp_path):
    folder = tmp_path / "data" / "bowls"
    folder.mkdir(parents=True)
    client = _client(tmp_path)
    response = client.post(
        "/train/config",
        json={"model": "sd15", "dataset": "data/bowls", "output_name": "ember"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["command"].startswith("python -m proxyfirefly train run")
    saved = (tmp_path / "configs" / "local-lora.yaml").read_text(encoding="utf-8")
    assert "output_name: ember" in saved
    assert "resolution: 512" in saved
