import pytest

from proxyfirefly.errors import UserError
from proxyfirefly.train_config import TrainConfig, dump_config, load_config, train_command


def test_defaults_fill_resolution_and_alpha():
    config = TrainConfig(model="sdxl").normalized()
    assert config.resolution == 1024
    assert config.lora_alpha == 8


def test_yaml_round_trip(tmp_path):
    path = tmp_path / "lora.yaml"
    dump_config(TrainConfig(model="sd15", output_name="ember", dataset="data/example-dataset"), path)
    loaded = load_config(path)
    assert loaded.model == "sd15"
    assert loaded.resolution == 512
    assert loaded.output_name == "ember"


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "lora.yaml"
    path.write_text("model: sd15\nextra: 1\n", encoding="utf-8")
    with pytest.raises(UserError):
        load_config(path)


def test_checked_in_configs_load():
    root = __import__("proxyfirefly.paths", fromlist=["project_root"]).project_root()
    assert load_config(root / "configs" / "sd15-lora.yaml").model == "sd15"
    assert load_config(root / "configs" / "sdxl-lora.yaml").resolution == 1024


def test_command_points_at_the_module():
    assert train_command().endswith("configs/local-lora.yaml")
