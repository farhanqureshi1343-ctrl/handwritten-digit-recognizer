"""End-to-end Flask web app and `/predict` API tests."""

import base64
import io
from PIL import Image, ImageDraw

from app import create_app
from src.config import set_seed
from src.models import build_mlp_model


def _pil_to_data_url(img: Image.Image) -> str:
    # Convert a PIL image into a base64 PNG string just like browser canvas.toDataURL().
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_test_client(with_models: bool = True):
    # Spin up an in-memory Flask test client using lightweight dummy MLPs.
    set_seed(42)
    models = (
        {
            "relu": build_mlp_model(depth=2, width=32, activation="relu", dropout=0.0, use_bn=False),
            "tanh": build_mlp_model(depth=2, width=32, activation="tanh", dropout=0.0, use_bn=False),
        }
        if with_models
        else {}
    )
    results = {
        "best_activation": "relu",
        "architecture": {
            "depth": 2,
            "width": 32,
            "dropout": 0.0,
            "use_bn": False,
            "lr": 0.001,
            "epochs": 1,
            "seed": 42,
        },
        "results": [
            {
                "activation": "relu",
                "label": "ReLU",
                "parameters": 1000,
                "best_epoch": 1,
                "best_val_acc": 95.0,
                "test_acc": 95.0,
                "test_loss": 0.15,
                "overfit_gap_pct": 0.5,
                "train_seconds": 1.0,
            }
        ],
    }
    flask_app = create_app(models=models, results=results)
    return flask_app.test_client()


def test_home_and_metadata_endpoints() -> None:
    # Check that homepage HTML, /api/models, and /api/results all return HTTP 200.
    client = _build_test_client()
    assert client.get("/").status_code == 200

    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    data = models_resp.get_json()
    assert data["best_activation"] == "relu"
    assert [m["key"] for m in data["models"]] == ["relu", "tanh"]

    res_resp = client.get("/api/results")
    assert res_resp.status_code == 200
    assert res_resp.get_json()["best_activation"] == "relu"


def test_predict_drawn_digit_returns_probabilities() -> None:
    # Draw a digit '7'-like stroke and check /predict returns 10 probabilities and preview.
    client = _build_test_client()
    img = Image.new("L", (280, 280), color=0)
    draw = ImageDraw.Draw(img)
    draw.line([(90, 60), (190, 60), (120, 220)], fill=255, width=18)

    resp = client.post(
        "/predict",
        json={"image": _pil_to_data_url(img), "activation": "relu"},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["is_blank"] is False
    assert 0 <= body["predicted_digit"] <= 9
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1.0) < 0.02
    assert len(body["all_models"]) == 2
    assert body["preview_data_url"].startswith("data:image/png;base64,")


def test_predict_blank_canvas_and_bad_requests() -> None:
    # Verify blank canvas returns is_blank=True and missing JSON returns HTTP 400.
    client = _build_test_client()
    blank = Image.new("L", (280, 280), color=0)
    resp = client.post("/predict", json={"image": _pil_to_data_url(blank)})
    assert resp.status_code == 200
    assert resp.get_json()["is_blank"] is True

    bad_resp = client.post("/predict", json={})
    assert bad_resp.status_code == 400


def test_predict_returns_503_when_untrained() -> None:
    # Verify /predict returns HTTP 503 when no model checkpoints are loaded.
    client = _build_test_client(with_models=False)
    img = Image.new("L", (28, 28), color=0)
    resp = client.post("/predict", json={"image": _pil_to_data_url(img)})
    assert resp.status_code == 503
