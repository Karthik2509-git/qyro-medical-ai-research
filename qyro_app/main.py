"""QYRO demo API: photo + questionnaire in, structured findings out.

Run:  uvicorn qyro_app.main:app --port 8000
Mock: QYRO_VISION_MODE=mock uvicorn qyro_app.main:app --port 8000
LLM:  set GROQ_API_KEY or GEMINI_API_KEY (optionally QYRO_LLM_PROVIDER / QYRO_LLM_MODEL); without a key the
      explanation comes from the deterministic clinical guidance engine.
"""
import logging
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from qyro_app import config, explain, quality, retrieval, rules
from qyro_app.llm import configured_provider_name, get_provider
from qyro_app.schemas import AnalysisResponse, QualityStatus, Questionnaire
from qyro_app.vision import get_vision_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("qyro_app")

STATIC_DIR = Path(__file__).parent / "static"

SAMPLE_CATALOG = [
    {
        "id": "case1_routine_acne.jpg",
        "label": "Close-up Acne",
        "description": "Close-up facial lesion view (ideal for subtype + lesion detection)",
    },
    {
        "id": "case2_fullface_acne.jpg",
        "label": "Full-Face Assessment",
        "description": "Full-face clinical photo (tests severity grading & quality checks)",
    },
    {
        "id": "case3_landscape_wrong_photo.jpg",
        "label": "Non-Skin Control",
        "description": "Out-of-scope landscape image (verifies quality gate rejection)",
    },
]

app = FastAPI(title="QYRO Acne Decision Support", version="0.2.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
vision_models = get_vision_models()
llm_provider = get_provider()


def _prepare_llm_thumbnail(image_bgr: np.ndarray, max_dim: int = 768) -> bytes | None:
    """Create a compact RGB JPEG for optional multimodal LLM visual observation."""
    if not config.LLM_VISION_ENABLED:
        return None
    h, w = image_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    resized = cv2.resize(image_bgr, (int(round(w * scale)), int(round(h * scale)))) if scale < 1.0 else image_bgr
    ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "schema_version": config.SCHEMA_VERSION,
        "vision_mode": config.VISION_MODE,
        "vision_backend": config.VISION_BACKEND,
        "models": {
            "detector": config.DETECTOR_ONNX.exists() or config.DETECTOR_WEIGHTS.exists(),
            "subtype": config.SUBTYPE_ONNX.exists() or config.SUBTYPE_WEIGHTS.exists(),
            "severity": config.SEVERITY_ONNX.exists() or config.SEVERITY_WEIGHTS.exists(),
            "onnx_ready": all(p.exists() for p in (config.DETECTOR_ONNX, config.SUBTYPE_ONNX, config.SEVERITY_ONNX)),
        },
        "llm": {
            "provider": configured_provider_name(),
            "model": getattr(llm_provider, "model", None),
            "enabled": llm_provider is not None,
            "vision_enabled": bool(
                llm_provider is not None and config.LLM_VISION_ENABLED and getattr(llm_provider, "supports_vision", False)
            ),
        },
    }


@app.get("/api/samples")
def list_samples():
    available = []
    for item in SAMPLE_CATALOG:
        path = config.DEMO_SAMPLES_DIR / item["id"]
        if path.exists():
            available.append({**item, "url": f"/api/samples/{item['id']}"})
    return {"samples": available}


@app.get("/api/samples/{sample_name}")
def get_sample(sample_name: str):
    allowed = {item["id"] for item in SAMPLE_CATALOG}
    if sample_name not in allowed:
        raise HTTPException(status_code=404, detail="Sample not found")
    path = config.DEMO_SAMPLES_DIR / sample_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample file missing")
    return FileResponse(path, media_type="image/jpeg")


# Plain `def` so FastAPI runs it in a worker thread: model inference and the LLM call are blocking.
@app.post("/api/v1/analyze", response_model=AnalysisResponse)
def analyze(image: UploadFile = File(...), questionnaire: str = Form("{}")):
    request_id = uuid.uuid4().hex[:12]
    timings = {}
    started = time.perf_counter()

    try:
        context = Questionnaire.model_validate_json(questionnaire or "{}")
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_QUESTIONNAIRE", "errors": exc.errors(include_url=False)})

    if image.content_type not in config.ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail={"code": "UNSUPPORTED_IMAGE_TYPE", "message": "Upload a JPG, PNG or WebP photo."})
    data = image.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"code": "IMAGE_TOO_LARGE", "message": "Photo must be 10 MB or smaller."})
    image_bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=422, detail={"code": "INVALID_IMAGE", "message": "The file could not be read as an image."})

    t = time.perf_counter()
    image_quality = quality.assess_quality(image_bgr)
    timings["quality_ms"] = round((time.perf_counter() - t) * 1000, 1)

    findings = None
    if image_quality.status != QualityStatus.reject:
        t = time.perf_counter()
        findings = vision_models.analyze(image_bgr)
        timings["vision_ms"] = round((time.perf_counter() - t) * 1000, 1)

    flags, recommendation, summary = rules.evaluate(image_quality, findings, context, mock=config.VISION_MODE == "mock")

    evidence, explanation = [], None
    if findings is not None:
        evidence = retrieval.retrieve(findings, flags, context)
        t = time.perf_counter()
        llm_thumb = _prepare_llm_thumbnail(image_bgr) if getattr(llm_provider, "supports_vision", False) else None
        explanation = explain.explain(
            findings, flags, recommendation, summary, context, evidence, llm_provider, image_jpeg=llm_thumb
        )
        timings["explanation_ms"] = round((time.perf_counter() - t) * 1000, 1)
    timings["total_ms"] = round((time.perf_counter() - started) * 1000, 1)

    logger.info("request=%s quality=%s recommendation=%s flags=%s explanation=%s timings=%s",
                request_id, image_quality.status.value, recommendation.value, [f.code for f in flags],
                explanation.source if explanation else None, timings)
    return AnalysisResponse(
        schema_version=config.SCHEMA_VERSION,
        request_id=request_id,
        image_quality=image_quality,
        vision_findings=findings,
        safety_flags=flags,
        recommendation=recommendation,
        summary=summary,
        retrieved_evidence=evidence,
        explanation=explanation,
        disclaimer=rules.DISCLAIMER,
        latency_ms=timings,
    )
