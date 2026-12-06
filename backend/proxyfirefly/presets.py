"""Model registry, canvas sizes, and style suffixes.

The studio samples two latent diffusion checkpoints. Both are PyTorch weights
in the Diffusers layout. SDXL is the default for finished images. SD 1.5 is
the lighter base for a first LoRA.
"""

from proxyfirefly.errors import UserError

MODELS: dict[str, dict] = {
    "sdxl": {
        "key": "sdxl",
        "id": "stabilityai/stable-diffusion-xl-base-1.0",
        "label": "SDXL 1.0",
        "family": "sdxl",
        "blurb": "Higher detail. Plan on a GPU with about 8 GB to sample, and more to train.",
        "default_steps": 30,
        "default_guidance": 6.0,
        "default_resolution": 1024,
    },
    "sd15": {
        "key": "sd15",
        "id": "sd-legacy/stable-diffusion-v1-5",
        "label": "Stable Diffusion 1.5",
        "family": "sd15",
        "blurb": "Lighter. The practical base for a first LoRA on a single consumer GPU.",
        "default_steps": 30,
        "default_guidance": 7.5,
        "default_resolution": 512,
    },
}

# Override a checkpoint id without editing code, for a mirror or a fine-tune
# that still uses the same architecture.
MODEL_ID_ENV = {
    "sdxl": "PROXYFIREFLY_SDXL_ID",
    "sd15": "PROXYFIREFLY_SD15_ID",
}

ASPECTS: dict[str, dict] = {
    "square": {"label": "Square", "ratio": "1:1"},
    "portrait": {"label": "Portrait", "ratio": "3:4"},
    "landscape": {"label": "Landscape", "ratio": "4:3"},
    "story": {"label": "Story", "ratio": "9:16"},
    "wide": {"label": "Wide", "ratio": "16:9"},
}

SIZES: dict[str, dict[str, tuple[int, int]]] = {
    "sdxl": {
        "square": (1024, 1024),
        "portrait": (896, 1152),
        "landscape": (1152, 896),
        "story": (768, 1344),
        "wide": (1344, 768),
    },
    "sd15": {
        "square": (512, 512),
        "portrait": (512, 768),
        "landscape": (768, 512),
        "story": (512, 912),
        "wide": (768, 432),
    },
}

STYLES: dict[str, dict[str, str]] = {
    "none": {"label": "None", "suffix": ""},
    "photograph": {
        "label": "Photograph",
        "suffix": "photograph, natural light, true-to-life color",
    },
    "illustration": {
        "label": "Illustration",
        "suffix": "illustration with deliberate linework and a full palette",
    },
    "poster": {
        "label": "Poster",
        "suffix": "graphic poster, bold shapes, clear silhouette",
    },
    "product": {
        "label": "Product",
        "suffix": "product photograph on a clean ground, soft shadow",
    },
    "watercolor": {
        "label": "Watercolor",
        "suffix": "watercolor on cold-press paper, visible pigment bloom",
    },
    "noir": {
        "label": "Noir",
        "suffix": "black and white, hard light, deep shadow",
    },
    "daylight": {
        "label": "Daylight",
        "suffix": "soft daylight, airy, gentle contrast",
    },
}

SCHEDULERS = ("euler_a", "dpm", "ddim")

DEFAULT_NEGATIVE = "blurry, low resolution, watermark, text, extra limbs, distorted anatomy"


def model_id(key: str) -> str:
    import os

    spec = MODELS.get(key)
    if spec is None:
        raise UserError(f"Unknown model '{key}'.")
    return os.environ.get(MODEL_ID_ENV[key], spec["id"])


def snap_dimension(value: int) -> int:
    """Latent diffusion wants spatial sizes divisible by 8, the VAE scale."""
    snapped = (int(value) // 8) * 8
    return max(256, min(1536, snapped))


def resolve_size(model: str, aspect: str, width: int | None, height: int | None) -> tuple[int, int]:
    if model not in MODELS:
        raise UserError(f"Unknown model '{model}'.")
    if width is not None and height is not None:
        return snap_dimension(width), snap_dimension(height)
    family = MODELS[model]["family"]
    try:
        return SIZES[family][aspect]
    except KeyError as exc:
        raise UserError(f"Unknown aspect '{aspect}'.") from exc


def compose_prompt(prompt: str, style: str) -> str:
    text = prompt.strip()
    if not text:
        raise UserError("Write a prompt first.")
    if style not in STYLES:
        raise UserError(f"Unknown style '{style}'.")
    suffix = STYLES[style]["suffix"]
    if not suffix:
        return text
    return f"{text}, {suffix}"


def resolve_negative(negative: str | None) -> str:
    text = (negative or "").strip()
    return text or DEFAULT_NEGATIVE


def public_presets() -> dict:
    return {
        "models": [
            {
                "key": spec["key"],
                "label": spec["label"],
                "blurb": spec["blurb"],
                "default_steps": spec["default_steps"],
                "default_guidance": spec["default_guidance"],
                "default_resolution": spec["default_resolution"],
                "aspects": {
                    name: {"width": SIZES[spec["family"]][name][0], "height": SIZES[spec["family"]][name][1]}
                    for name in ASPECTS
                },
            }
            for spec in MODELS.values()
        ],
        "aspects": [
            {"key": key, "label": spec["label"], "ratio": spec["ratio"]} for key, spec in ASPECTS.items()
        ],
        "styles": [{"key": key, "label": spec["label"]} for key, spec in STYLES.items()],
        "schedulers": [
            {"key": "euler_a", "label": "Euler a"},
            {"key": "dpm", "label": "DPM++ 2M Karras"},
            {"key": "ddim", "label": "DDIM"},
        ],
        "default_negative": DEFAULT_NEGATIVE,
    }
