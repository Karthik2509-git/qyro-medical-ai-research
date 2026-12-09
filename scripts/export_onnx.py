"""Export production PyTorch models (.pt) to ONNX (.onnx) and verify numerical parity.

Run locally (when PyTorch loads) or inside a Linux Docker container:
    python scripts/export_onnx.py
"""
from pathlib import Path
import cv2
import numpy as np
import torch
import timm
import onnxruntime as ort
from PIL import Image
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models" / "production"

DETECTOR_PT = MODELS_DIR / "qyro_acne_v1_best.pt"
SUBTYPE_PT = MODELS_DIR / "qyro_subtype_v1_best.pt"
SEVERITY_PT = MODELS_DIR / "qyro_severity_v1_best.pt"
SAMPLE_IMG = REPO_ROOT / "demo_samples" / "case1_routine_acne.jpg"


def _sample_tensor() -> torch.Tensor:
    if SAMPLE_IMG.exists():
        img = cv2.imread(str(SAMPLE_IMG))
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    else:
        pil = Image.fromarray(np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8))
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return tf(pil).unsqueeze(0)


def export_detector() -> None:
    target = DETECTOR_PT.with_suffix(".onnx")
    if not target.exists():
        from ultralytics import YOLO
        print(f"Exporting detector: {DETECTOR_PT}")
        model = YOLO(str(DETECTOR_PT))
        exported = Path(model.export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False))
        if exported.resolve() != target.resolve():
            exported.replace(target)
    sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    dummy = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: dummy})[0]
    print(f"Detector ONNX OK: {target.name} ({target.stat().st_size / 1e6:.2f} MB), shape={out.shape}")


def export_classifier(pt_path: Path, num_classes: int, label: str) -> None:
    print(f"Exporting {label}: {pt_path}")
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=num_classes)
    state = torch.load(pt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    sample = _sample_tensor()
    target = pt_path.with_suffix(".onnx")

    torch.onnx.export(
        model,
        sample,
        str(target),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )

    with torch.no_grad():
        pt_out = model(sample).numpy()
    sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": sample.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"  -> {target.name} ({target.stat().st_size / 1e6:.2f} MB)")
    print(f"     PyTorch logits: {np.round(pt_out[0], 4)}")
    print(f"     ONNX    logits: {np.round(ort_out[0], 4)}")
    print(f"     max abs diff:   {max_diff:.2e}")
    assert max_diff < 1e-2, f"Parity check failed for {target.name}: {max_diff}"


def main() -> None:
    export_detector()
    export_classifier(SUBTYPE_PT, num_classes=9, label="subtype classifier")
    export_classifier(SEVERITY_PT, num_classes=3, label="severity grader")
    print("All 3 models exported and verified.")


if __name__ == "__main__":
    main()
