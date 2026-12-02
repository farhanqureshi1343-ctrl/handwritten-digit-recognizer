"""Inference helpers for predicting digits from user drawings and saved checkpoints.

Techniques referenced from IriXsi/LAB_works_AIML302:
- Lab 4 (Lab4_A85205223012.ipynb): Device handling (`cpu`/`cuda`) and `unsqueeze`.
- Lab 6 (Lab6_A85205223012.ipynb): Rebuilding the exact `build_mlp_model`
  architecture from saved config and loading `state_dict` via `torch.load`.
- Lab 8 (Lab8_A85205223012.ipynb): Converting raw logits into confidence
  probabilities via `torch.softmax(logits, dim=1)` inside `torch.no_grad()`.
"""

import base64
import io
from pathlib import Path
from typing import Dict, List, Optional
from PIL import Image
import torch

from src.config import ARTIFACTS_DIR, get_device
from src.data import preprocess_drawn_image
from src.models import ACTIVATION_LABELS, DigitMLP, build_mlp_model


def load_trained_model(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
) -> DigitMLP:
    """Load a saved checkpoint into a matching `DigitMLP` in `eval()` mode (Lab 6)."""
    # Read saved weights + config, rebuild the matching DigitMLP, and switch to eval mode.
    if device is None:
        device = get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = checkpoint["config"]
    model = build_mlp_model(
        depth=cfg["depth"],
        width=cfg["width"],
        activation=cfg["activation"],
        dropout=cfg["dropout"],
        use_bn=cfg["use_bn"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model


def decode_data_url_image(data_url: str) -> Image.Image:
    """Decode a base64 PNG/JPEG data URL (or raw base64 string) into a PIL Image."""
    # Strip the "data:image/png;base64," prefix if present and decode bytes into an Image.
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw_bytes = base64.b64decode(encoded)
    return Image.open(io.BytesIO(raw_bytes))


def encode_preview_png(preview_uint8) -> str:
    """Encode a 28x28 uint8 array as a base64 PNG data URL for UI inspection."""
    # Turn the 28x28 centered numpy image back into a PNG string for browser display.
    pil_img = Image.fromarray(preview_uint8, mode="L")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def predict_pil_image(
    model: DigitMLP,
    image: Image.Image,
    device: Optional[torch.device] = None,
) -> Dict:
    """Run MNIST-style preprocessing + MLP inference on a drawn PIL image."""
    if device is None:
        device = next(model.parameters()).device

    # Center and normalize the drawn digit; return early if the pad is blank.
    tensor, preview_uint8, is_blank = preprocess_drawn_image(image)
    if is_blank:
        return {
            "is_blank": True,
            "predicted_digit": None,
            "confidence": 0.0,
            "probabilities": [0.0] * 10,
            "activation": model.activation_name,
            "activation_label": ACTIVATION_LABELS.get(model.activation_name, model.activation_name),
            "preview_data_url": encode_preview_png(preview_uint8),
        }

    # Run the model in eval mode without gradients and turn scores into probabilities.
    model.eval()
    with torch.no_grad():  # Lab 5 & Lab 8: disable gradient tracking for inference
        batch = tensor.unsqueeze(0).to(device)  # (1, 1, 28, 28) -> flattened inside DigitMLP
        logits = model(batch)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()  # Lab 8

    # Pick the digit (0-9) with the highest probability and return the full result.
    pred_digit = int(max(range(len(probs)), key=lambda idx: probs[idx]))
    return {
        "is_blank": False,
        "predicted_digit": pred_digit,
        "confidence": round(float(probs[pred_digit]), 4),
        "probabilities": [round(float(p), 4) for p in probs],
        "activation": model.activation_name,
        "activation_label": ACTIVATION_LABELS.get(model.activation_name, model.activation_name),
        "preview_data_url": encode_preview_png(preview_uint8),
    }


def load_available_models(
    artifacts_dir: Path = ARTIFACTS_DIR,
    device: Optional[torch.device] = None,
) -> Dict[str, DigitMLP]:
    """Load all trained activation checkpoints present in `artifacts_dir`."""
    # Load every mlp_<activation>.pt file (or fall back to best_model.pt if needed).
    if device is None:
        device = get_device()
    models: Dict[str, DigitMLP] = {}
    for ckpt_file in sorted(artifacts_dir.glob("mlp_*.pt")):
        act_name = ckpt_file.stem.replace("mlp_", "", 1)
        models[act_name] = load_trained_model(ckpt_file, device=device)

    best_file = artifacts_dir / "best_model.pt"
    if not models and best_file.exists():
        best_model = load_trained_model(best_file, device=device)
        models[best_model.activation_name] = best_model
    return models
