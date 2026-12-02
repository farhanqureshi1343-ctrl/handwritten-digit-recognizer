"""Integration test verifying trained checkpoints and live Flask app wiring."""

import base64
import io
from PIL import Image, ImageDraw
import pytest

from app import create_app
from src.config import ARTIFACTS_DIR


def test_real_artifacts_and_app_if_trained() -> None:
    # Skip cleanly if models are not trained yet; otherwise test real Flask + checkpoints.
    best_ckpt = ARTIFACTS_DIR / "best_model.pt"
    if not best_ckpt.exists():
        pytest.skip("Trained artifacts not present yet; run `python run_experiment.py`.")

    # Load all real saved models and verify the page and chart routes respond 200.
    flask_app = create_app()
    client = flask_app.test_client()

    assert client.get("/").status_code == 200
    assert client.get("/artifacts/activation_comparison.png").status_code == 200
    assert client.get("/artifacts/confusion_matrix.png").status_code == 200

    # Draw a clean '0' oval on a 280x280 pad and confirm the real AI predicts 0.
    img = Image.new("L", (280, 280), color=0)
    draw = ImageDraw.Draw(img)
    draw.ellipse([(80, 50), (200, 230)], outline=255, width=22)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    resp = client.post("/predict", json={"image": data_url})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["is_blank"] is False
    assert body["predicted_digit"] == 0
    assert len(body["all_models"]) == 4
