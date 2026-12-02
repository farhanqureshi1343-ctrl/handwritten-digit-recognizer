"""Flask web application for interactive handwritten digit recognition.

Connects the AIML302 PyTorch MLP models (`src/models.py`, `src/inference.py`)
to an HTML5 drawing canvas where users can test ReLU, LeakyReLU, Tanh, and
Sigmoid models live and inspect experiment plots from `artifacts/`.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Optional
from flask import Flask, jsonify, render_template, request, send_from_directory

from src.config import ARTIFACTS_DIR, get_device
from src.inference import decode_data_url_image, load_available_models, predict_pil_image
from src.models import ACTIVATION_LABELS, DigitMLP


def _load_results_json(artifacts_dir: Path) -> Dict:
    # Load saved experiment benchmark JSON if training has already been run.
    results_path = artifacts_dir / "comparison_results.json"
    if not results_path.exists():
        return {}
    return json.loads(results_path.read_text(encoding="utf-8"))


def create_app(
    models: Optional[Dict[str, DigitMLP]] = None,
    results: Optional[Dict] = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Flask:
    """Create and configure the Flask application instance."""
    # Initialize Flask and load trained models + experiment summary into app config.
    app = Flask(__name__)
    device = get_device()
    loaded_models = models if models is not None else load_available_models(artifacts_dir, device)
    loaded_results = results if results is not None else _load_results_json(artifacts_dir)

    app.config["MODELS"] = loaded_models
    app.config["RESULTS"] = loaded_results
    app.config["ARTIFACTS_DIR"] = artifacts_dir

    @app.get("/")
    def index():
        # Render the main drawing page with the model dropdown and benchmark table.
        model_options = [
            {"key": k, "label": ACTIVATION_LABELS.get(k, k)}
            for k in app.config["MODELS"].keys()
        ]
        default_act = app.config["RESULTS"].get("best_activation")
        if default_act not in app.config["MODELS"] and model_options:
            default_act = model_options[0]["key"]
        return render_template(
            "index.html",
            model_options=model_options,
            default_activation=default_act,
            results=app.config["RESULTS"],
        )

    @app.get("/api/models")
    def list_models():
        # Return JSON list of available activation models and the best model name.
        return jsonify(
            {
                "models": [
                    {"key": k, "label": ACTIVATION_LABELS.get(k, k)}
                    for k in app.config["MODELS"].keys()
                ],
                "best_activation": app.config["RESULTS"].get("best_activation"),
            }
        )

    @app.get("/api/results")
    def get_results():
        # Return the full MNIST comparison results JSON.
        return jsonify(app.config["RESULTS"])

    @app.get("/artifacts/<path:filename>")
    def serve_artifact(filename: str):
        # Serve saved PNG charts (confusion matrix, learning curves, etc.) to the browser.
        return send_from_directory(app.config["ARTIFACTS_DIR"], filename)

    @app.post("/predict")
    def predict():
        # Return 503 if no trained .pt models exist yet.
        models_map: Dict[str, DigitMLP] = app.config["MODELS"]
        if not models_map:
            return (
                jsonify({"error": "No trained models found. Run `python run_experiment.py` first."}),
                503,
            )

        # Read the base64 image sent from the browser and return 400 if missing.
        payload = request.get_json(silent=True) or {}
        image_data = payload.get("image")
        if not image_data or not isinstance(image_data, str):
            return jsonify({"error": "Missing base64 `image` field in request JSON."}), 400

        # Pick requested activation, or fall back to the winning model.
        requested_act = payload.get("activation")
        if requested_act not in models_map:
            requested_act = app.config["RESULTS"].get("best_activation")
        if requested_act not in models_map:
            requested_act = next(iter(models_map))

        # Decode base64 PNG into a PIL image and run prediction on the selected model.
        try:
            pil_image = decode_data_url_image(image_data)
        except Exception as exc:
            return jsonify({"error": f"Invalid image payload: {exc}"}), 400

        primary = predict_pil_image(models_map[requested_act], pil_image)

        # Also evaluate all loaded activations side-by-side on the exact same drawing
        all_predictions = []
        if not primary["is_blank"]:
            for act_key, mdl in models_map.items():
                res = predict_pil_image(mdl, pil_image)
                all_predictions.append(
                    {
                        "activation": act_key,
                        "label": res["activation_label"],
                        "predicted_digit": res["predicted_digit"],
                        "confidence": res["confidence"],
                    }
                )

        primary["all_models"] = all_predictions
        return jsonify(primary)

    return app


def main() -> None:
    # Read --host/--port CLI flags and start the local Flask web server.
    parser = argparse.ArgumentParser(description="Run Handwritten Digit Recognizer web app.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=5000, help="Port to listen on")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    args = parser.parse_args()

    app = create_app()
    if not app.config["MODELS"]:
        print("Warning: no checkpoints found in artifacts/. Run `python run_experiment.py` first.")
    print(f"Serving Handwritten Digit Recognizer at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
