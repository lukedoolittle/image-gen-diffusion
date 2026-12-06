from proxyfirefly.presets import compose_prompt, resolve_negative, resolve_size, snap_dimension
from proxyfirefly.errors import UserError
import pytest


def test_snap_is_multiple_of_eight():
    assert snap_dimension(1000) == 1000
    assert snap_dimension(1001) == 1000
    assert snap_dimension(10) == 256
    assert snap_dimension(4000) == 1536


def test_aspect_sizes_follow_the_family():
    assert resolve_size("sdxl", "square", None, None) == (1024, 1024)
    assert resolve_size("sd15", "portrait", None, None) == (512, 768)
    assert resolve_size("sdxl", "square", 768, 512) == (768, 512)


def test_style_suffix_is_appended():
    assert compose_prompt("a ceramic bowl", "none") == "a ceramic bowl"
    assert compose_prompt("a ceramic bowl", "noir").endswith("deep shadow")


def test_blank_negative_uses_the_default():
    assert "watermark" in resolve_negative("  ")
    assert resolve_negative("no text") == "no text"


def test_unknown_style_is_rejected():
    with pytest.raises(UserError):
        compose_prompt("a bowl", "oil-painting")
