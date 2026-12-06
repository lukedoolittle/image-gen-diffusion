from pathlib import Path


def project_root() -> Path:
    """Repo root, whether the package is run from a checkout or an editable install."""
    start = Path(__file__).resolve().parent
    for candidate in (start, *start.parents):
        if (candidate / "backend" / "pyproject.toml").is_file() and (candidate / "package.json").is_file():
            return candidate
    return Path(__file__).resolve().parents[2]


def resolve_inside(root: Path, raw: str) -> Path:
    """Resolve a user path and refuse anything outside the project."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("Path is required.")
    candidate = Path(text)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    root_resolved = root.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise ValueError("That path is outside the project.")
    return resolved


def relative_to_root(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()
