from PIL import Image

from proxyfirefly.dataset import inspect_dataset


def _image(path, color=(180, 90, 50)):
    Image.new("RGB", (80, 64), color).save(path)


def test_sidecar_captions(tmp_path):
    _image(tmp_path / "bowl.png")
    (tmp_path / "bowl.txt").write_text("an ember bowl\n", encoding="utf-8")
    _image(tmp_path / "cup.png", (20, 20, 20))
    report = inspect_dataset(tmp_path)
    assert report.images == 2
    assert report.captions == 1
    assert report.missing_captions == ["cup.png"]
    assert not report.ok


def test_metadata_jsonl_wins(tmp_path):
    _image(tmp_path / "bowl.png")
    (tmp_path / "bowl.txt").write_text("ignored sidecar", encoding="utf-8")
    (tmp_path / "metadata.jsonl").write_text(
        '{"file_name": "bowl.png", "text": "from the jsonl"}\n',
        encoding="utf-8",
    )
    report = inspect_dataset(tmp_path)
    assert report.ok
    assert report.samples[0].caption == "from the jsonl"
    assert any("metadata.jsonl" in warning for warning in report.warnings)


def test_metadata_cannot_escape_the_folder(tmp_path):
    outside = tmp_path.parent / "secret.png"
    _image(outside)
    (tmp_path / "metadata.jsonl").write_text(
        '{"file_name": "../secret.png", "text": "nope"}\n',
        encoding="utf-8",
    )
    report = inspect_dataset(tmp_path)
    assert not report.ok
    assert report.unreadable == ["../secret.png"]
