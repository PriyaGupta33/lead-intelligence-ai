"""Flask REST API for AI-Powered Lead Scoring & Conversion Intelligence.

Endpoints:
- GET  /health
- POST /score
- POST /batch-score
"""

from __future__ import annotations

import os
from dotenv import load_dotenv
from flask import Flask, jsonify, request
from werkzeug.exceptions import BadRequest, HTTPException

from config import (
    ALL_FEATURES,
    API_COST_PER_100_REQUESTS_USD,
    FALSE_NEGATIVE_COST_USD,
    FALSE_POSITIVE_COST_USD,
    REQUIRED_API_FIELDS,
)
from lead_scoring import LeadScorer, LeadValidationError

load_dotenv()


def create_app(scorer: LeadScorer | None = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    lead_scorer = scorer or LeadScorer()

    @app.errorhandler(BadRequest)
    def handle_bad_request(err: BadRequest):
        return jsonify({"error": "InvalidRequest", "message": "Malformed JSON or bad request body."}), 400

    @app.errorhandler(HTTPException)
    def handle_http_exception(err: HTTPException):
        return jsonify({"error": err.name, "message": err.description}), err.code

    @app.get("/health")
    def health():
        return (
            jsonify(
                {
                    "status": "ok",
                    "model_loaded": True,
                    "model_name": lead_scorer.best_model_name,
                    "decision_threshold": lead_scorer.threshold,
                    "required_fields": REQUIRED_API_FIELDS,
                    "all_supported_fields": ALL_FEATURES,
                    "api_cost_per_100_requests_usd": API_COST_PER_100_REQUESTS_USD,
                }
            ),
            200,
        )

    @app.post("/score")
    def score_single():
        if not request.is_json:
            return jsonify({"error": "UnsupportedMediaType", "message": "Content-Type must be application/json."}), 400

        payload = request.get_json(silent=False)
        include_what_if = False
        if isinstance(payload, dict) and "include_what_if" in payload:
            raw_flag = payload.pop("include_what_if")
            if not isinstance(raw_flag, bool):
                return jsonify({"error": "ValidationError", "details": ["'include_what_if' must be a boolean."]}), 400
            include_what_if = raw_flag
        elif request.args.get("include_what_if", "").lower() == "true":
            include_what_if = True

        try:
            result = lead_scorer.score_enquiry(payload)
            if include_what_if:
                result["what_if"] = lead_scorer.what_if_analysis(payload)
            return jsonify(result), 200
        except LeadValidationError as exc:
            return jsonify({"error": "ValidationError", "details": exc.errors}), 400

    @app.post("/batch-score")
    def score_batch():
        if not request.is_json:
            return jsonify({"error": "UnsupportedMediaType", "message": "Content-Type must be application/json."}), 400

        payload = request.get_json(silent=False)
        if isinstance(payload, dict):
            if "enquiries" not in payload:
                return jsonify({"error": "ValidationError", "details": ["Request object must contain an 'enquiries' list."]}), 400
            items = payload["enquiries"]
        elif isinstance(payload, list):
            items = payload
        else:
            return jsonify({"error": "ValidationError", "details": ["Body must be a JSON list or {'enquiries': [...]}."]}), 400

        if not isinstance(items, list) or len(items) == 0:
            return jsonify({"error": "ValidationError", "details": ["'enquiries' must be a non-empty list."]}), 400

        if len(items) > 1000:
            return jsonify({"error": "ValidationError", "details": ["Maximum batch size is 1,000 enquiries per request."]}), 400

        results = []
        item_errors = []
        for idx, item in enumerate(items):
            try:
                scored = lead_scorer.score_enquiry(item)
                if isinstance(item, dict) and "enquiry_id" in item:
                    scored["enquiry_id"] = item["enquiry_id"]
                results.append(scored)
            except LeadValidationError as exc:
                item_errors.append({"index": idx, "errors": exc.errors})

        if item_errors:
            return (
                jsonify(
                    {
                        "error": "BatchValidationError",
                        "message": f"{len(item_errors)} record(s) failed validation.",
                        "invalid_records": item_errors,
                    }
                ),
                400,
            )

        high_cnt = sum(1 for r in results if r["potential"] == "High")
        med_cnt = sum(1 for r in results if r["potential"] == "Medium")
        low_cnt = sum(1 for r in results if r["potential"] == "Low")
        avg_score = round(sum(r["lead_score"] for r in results) / len(results), 2)

        return (
            jsonify(
                {
                    "summary": {
                        "total_scored": len(results),
                        "average_lead_score": avg_score,
                        "high_potential": high_cnt,
                        "medium_potential": med_cnt,
                        "low_potential": low_cnt,
                        "estimated_api_cost_usd": round(
                            (len(results) / 100.0) * API_COST_PER_100_REQUESTS_USD, 4
                        ),
                        "cost_note": (
                            f"Local ML inference ($0.00 API cost; hosting/electricity excluded). "
                            f"Business risk assumptions: FP=${FALSE_POSITIVE_COST_USD:.2f}, FN=${FALSE_NEGATIVE_COST_USD:.2f}."
                        ),
                    },
                    "predictions": results,
                }
            ),
            200,
        )

    return app


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    flask_app = create_app()
    flask_app.run(host=host, port=port, debug=debug)
