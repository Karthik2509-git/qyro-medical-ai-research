import json
from pathlib import Path

import cv2
import pytest
from fastapi.testclient import TestClient

from qyro_app import config, explain, retrieval, rules
from qyro_app.schemas import (
    Classification, ClassProbability, Detection, ModelInfo, Questionnaire, Recommendation, SkinType, VisionFindings,
)


def _sample_findings(subtype="open_comedo", severity="stage_1"):
    info = ModelInfo(name="m", version="v", available=True)
    cls = lambda label, p: Classification(
        model=info,
        top_label=label,
        top_probability=p,
        probabilities=[ClassProbability(label=label, probability=p)],
    )
    return VisionFindings(
        detection=Detection(model=info, boxes=[], lesion_count=4, mean_confidence=0.65),
        subtype=cls(subtype, 0.85),
        severity=cls(severity, 0.78),
    )


def test_template_populates_skincare_diet_and_timeline():
    q = Questionnaire(skin_type=SkinType.oily)
    f = _sample_findings(subtype="open_comedo", severity="stage_1")
    flags, rec, summary = rules.evaluate(
        quality=__import__("qyro_app.quality", fromlist=["assess_quality"]).assess_quality(
            cv2.imread(str(config.DEMO_SAMPLES_DIR / "case1_routine_acne.jpg"))
        ) if (config.DEMO_SAMPLES_DIR / "case1_routine_acne.jpg").exists() else
        __import__("qyro_app.tests.test_quality_and_rules", fromlist=["passing_quality"]).passing_quality(),
        findings=f,
        questionnaire=q,
    )
    evidence = retrieval.retrieve(f, flags, q)
    out = explain.explain(f, flags, rec, summary, q, evidence, provider=None)
    assert out.skincare_routine
    ingredients = " ".join(s.ingredient.lower() for s in out.skincare_routine)
    assert "salicylic acid" in ingredients
    assert "niacinamide" in ingredients
    assert out.diet_recommendations
    assert "1 to 2 weeks" in out.action_timeline
    assert "4 to 8 weeks" in out.action_timeline


def test_pregnancy_blocks_retinoid_in_template_and_validator():
    q = Questionnaire(pregnant_or_breastfeeding=True)
    f = _sample_findings(subtype="open_comedo", severity="stage_1")
    evidence = retrieval.retrieve(f, [], q)
    out = explain.explain(f, [], Recommendation.routine_review, "4 lesions detected.", q, evidence, provider=None)
    ingredients = " ".join(s.ingredient.lower() for s in out.skincare_routine)
    assert "adapalene" not in ingredients
    assert "azelaic acid" in ingredients

    bad_draft = {
        "explanation": "The AI found 4 spots. A dermatologist should review this.",
        "skincare_routine": [
            {
                "timing": "PM",
                "ingredient": "Adapalene Gel",
                "concentration": "0.1%",
                "usage": "Apply nightly.",
                "purpose": "Pores.",
                "caution": "",
                "source_ids": [evidence[0].id],
            }
        ],
        "next_steps": [{"text": "Wash gently.", "source_ids": [evidence[0].id]}],
        "uncertainty_note": "Estimates only.",
    }
    draft, issues = explain.validate(
        json.dumps(bad_draft),
        explain.build_payload(f, [], Recommendation.routine_review, "4 lesions detected.", q),
        Recommendation.routine_review,
        evidence,
        q,
    )
    assert draft is None
    assert any("retinoid" in i for i in issues)


def test_skincare_percentages_from_retrieved_guidance_are_allowed():
    q = Questionnaire()
    f = _sample_findings(subtype="open_comedo", severity="stage_1")
    evidence = retrieval.retrieve(f, [], q)
    ids = [e.id for e in evidence]
    reply = {
        "explanation": "The AI found 4 spots that look mostly open comedo (85% confidence). A dermatologist should review this.",
        "skincare_routine": [
            {
                "timing": "AM",
                "ingredient": "Niacinamide",
                "concentration": "2% to 5%",
                "usage": "Apply serum after gentle cleansing.",
                "purpose": "Helps balance oil and redness.",
                "caution": "Patch test first.",
                "source_ids": [ids[0]],
            }
        ],
        "next_steps": [{"text": "Check skin tolerance over 1 to 2 weeks.", "source_ids": [ids[0]]}],
        "uncertainty_note": "Estimates must be confirmed by a dermatologist.",
    }
    draft, issues = explain.validate(
        json.dumps(reply),
        explain.build_payload(f, [], Recommendation.routine_review, "4 lesions detected.", q),
        Recommendation.routine_review,
        evidence,
        q,
    )
    assert draft is not None, issues


def test_samples_endpoint_and_onnx_real_inference():
    from qyro_app import main

    client = TestClient(main.app)
    samples = client.get("/api/samples").json()["samples"]
    if not samples:
        pytest.skip("demo_samples not present")
    assert any(s["id"] == "case1_routine_acne.jpg" for s in samples)

    if not all(p.exists() for p in (config.DETECTOR_ONNX, config.SUBTYPE_ONNX, config.SEVERITY_ONNX)):
        pytest.skip("ONNX models not exported yet")

    img_bytes = Path(config.DEMO_SAMPLES_DIR / "case1_routine_acne.jpg").read_bytes()
    res = client.post(
        "/api/v1/analyze",
        files={"image": ("case1.jpg", img_bytes, "image/jpeg")},
        data={"questionnaire": json.dumps({"skin_type": "oily"})},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["vision_findings"]["detection"]["model"]["available"] is True
    assert body["vision_findings"]["subtype"]["model"]["available"] is True
    assert body["vision_findings"]["severity"]["model"]["available"] is True
    assert body["explanation"]["skincare_routine"]
    assert body["explanation"]["diet_recommendations"]
    assert body["explanation"]["action_timeline"]
