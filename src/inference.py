from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

from src.classes import ANIME_CLASSES, NUM_CLASSES, get_display_name

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "20epoch-model.pth"
_LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"

IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class ModelLoadError(RuntimeError):
    """Raised when the model checkpoint cannot be loaded."""


class PredictionError(RuntimeError):
    """Raised when an image cannot be preprocessed or classified."""


@dataclass(frozen=True)
class PredictionResult:
    """Single class prediction returned by the classifier."""

    class_index: int
    raw_label: str
    label: str
    confidence: float


def get_device() -> torch.device:
    """Return the preferred compute device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    """Resolve the checkpoint path from argument, environment variable, or default."""
    if model_path is not None:
        return Path(model_path).expanduser().resolve()
    env_path = os.environ.get("ANIMEVISION_MODEL_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return DEFAULT_MODEL_PATH


def _validate_checkpoint_file(path: Path) -> None:
    if not path.is_file():
        raise ModelLoadError(f"Model checkpoint not found at '{path}'.")

    with path.open("rb") as handle:
        prefix = handle.read(len(_LFS_HEADER))

    if prefix == _LFS_HEADER:
        raise ModelLoadError(
            f"Model checkpoint at '{path}' is a Git LFS pointer. "
            "Run 'git lfs pull' to download the model weights."
        )


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            return checkpoint["state_dict"]
        return checkpoint
    raise ModelLoadError("Checkpoint format is invalid: expected a state_dict mapping.")


def load_model(
    model_path: str | Path | None = None,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, torch.device]:
    """Build ResNet-50 and load the fine-tuned anime classification weights."""
    resolved_path = resolve_model_path(model_path)
    _validate_checkpoint_file(resolved_path)
    resolved_device = device or get_device()

    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, NUM_CLASSES)

    try:
        checkpoint = torch.load(resolved_path, map_location=resolved_device, weights_only=True)
        state_dict = _extract_state_dict(checkpoint)
        model.load_state_dict(state_dict)
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError(f"Failed to load model weights from '{resolved_path}': {exc}") from exc

    model.to(resolved_device)
    model.eval()
    return model, resolved_device


def preprocess_image(image_source: Image.Image | str | Path | IO[bytes]) -> torch.Tensor:
    """Load an image, normalize it to RGB, and apply inference transforms."""
    try:
        if isinstance(image_source, Image.Image):
            rgb_image = image_source.convert("RGB")
        else:
            with Image.open(image_source) as opened:
                rgb_image = opened.convert("RGB")
    except (FileNotFoundError, OSError, UnidentifiedImageError) as exc:
        raise PredictionError(f"Unable to read image: {exc}") from exc

    return IMAGE_TRANSFORM(rgb_image).unsqueeze(0)


def predict_top_k(
    image_source: Image.Image | str | Path | IO[bytes],
    model: torch.nn.Module,
    device: torch.device,
    top_k: int = 3,
) -> list[PredictionResult]:
    """Return the top-K anime predictions sorted by descending confidence."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    tensor = preprocess_image(image_source).to(device)

    try:
        with torch.inference_mode():
            logits = model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
    except Exception as exc:
        raise PredictionError(f"Model inference failed: {exc}") from exc

    k = min(top_k, probabilities.shape[0], NUM_CLASSES)
    top_probs, top_indices = torch.topk(probabilities, k=k)

    results: list[PredictionResult] = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist(), strict=True):
        raw_label = ANIME_CLASSES[idx]
        results.append(
            PredictionResult(
                class_index=idx,
                raw_label=raw_label,
                label=get_display_name(raw_label),
                confidence=float(prob),
            )
        )
    return results
