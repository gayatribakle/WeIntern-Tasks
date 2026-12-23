"""Flask web application and REST API for the AI Content Generator."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from src.prompts import (
    build_generation_prompt,
    build_refinement_prompt,
    get_template_catalog,
)
from src.providers import ProviderError, get_provider_status, run_generation
from src.utils import (
    ValidationError,
    compute_content_metrics,
    parse_variation_seed,
    validate_generation_request,
    validate_refinement_request,
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def create_app() -> Flask:
    """Application factory for the AI Content Generator."""
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    app.config["JSON_SORT_KEYS"] = False
    app.config["TEMPLATES_AUTO_RELOAD"] = True

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            catalog=get_template_catalog(),
            provider_status=get_provider_status(),
        )

    @app.get("/api/health")
    def api_health():
        return jsonify({"status": "ok", "providers": get_provider_status()})

    @app.get("/api/templates")
    def api_templates():
        return jsonify(get_template_catalog())

    @app.post("/api/metrics")
    def api_metrics():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON body."}), 400
        text = str(payload.get("text") or "")
        return jsonify({"metrics": compute_content_metrics(text).to_dict()})

    @app.post("/api/generate")
    def api_generate():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Request body must be valid JSON."}), 400

        try:
            clean = validate_generation_request(payload)
            variation_seed = parse_variation_seed(payload.get("variation_seed"))
            prompt_bundle = build_generation_prompt(
                topic=clean["topic"],
                content_type=clean["content_type"],
                tone=clean["tone"],
                length=clean["length"],
                audience=clean["audience"],
                keywords=clean["keywords"],
                variation_seed=variation_seed,
            )
            result = run_generation(
                prompt=prompt_bundle,
                provider=clean["provider"],
                model=clean["model"],
                api_key=clean["api_key"],
                temperature=0.85 if variation_seed > 0 else 0.7,
            )
        except ValidationError as exc:
            return jsonify({"error": str(exc)}), 400
        except ProviderError as exc:
            return jsonify({"error": exc.message, "provider": exc.provider}), exc.status_code

        metrics = compute_content_metrics(result.content).to_dict()
        return jsonify(
            {
                "content": result.content,
                "provider": result.provider,
                "model": result.model,
                "is_demo": result.is_demo,
                "metrics": metrics,
                "prompt": {
                    "system": result.prompt_bundle.system_prompt,
                    "user": result.prompt_bundle.user_prompt,
                },
            }
        )

    @app.post("/api/refine")
    def api_refine():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Request body must be valid JSON."}), 400

        try:
            clean = validate_refinement_request(payload)
            prompt_bundle = build_refinement_prompt(
                previous_content=clean["previous_content"],
                instruction=clean["instruction"],
                content_type=clean["content_type"],
                tone=clean["tone"],
                topic=clean["topic"],
            )
            result = run_generation(
                prompt=prompt_bundle,
                provider=clean["provider"],
                model=clean["model"],
                api_key=clean["api_key"],
                temperature=0.6,
                is_refinement=True,
                previous_content=clean["previous_content"],
                refinement_instruction=clean["instruction"],
            )
        except ValidationError as exc:
            return jsonify({"error": str(exc)}), 400
        except ProviderError as exc:
            return jsonify({"error": exc.message, "provider": exc.provider}), exc.status_code

        metrics = compute_content_metrics(result.content).to_dict()
        return jsonify(
            {
                "content": result.content,
                "provider": result.provider,
                "model": result.model,
                "is_demo": result.is_demo,
                "metrics": metrics,
                "prompt": {
                    "system": result.prompt_bundle.system_prompt,
                    "user": result.prompt_bundle.user_prompt,
                },
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
