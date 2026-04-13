#!/usr/bin/env python3
# =========================================================
# Model    9: Asthma Severity Classifier
# Domain : Health & Medicine
# File   : asthma_severity_classifier.onnx
# Output : severity_score
# =========================================================
# Classifies asthma symptom severity from frequency, triggers, and medication use signals.
#
# Input features (shape [1, 5]):
#   [0] symptom_days_norm              — Symptom days per week / 7
#   [1] night_wakings                  — Night symptom awakenings / 4
#   [2] rescue_inhaler_use             — Rescue inhaler puffs per week / 14
#   [3] activity_limitation            — Exercise limitation 0–1
#   [4] trigger_exposure               — Environmental trigger exposure 0–1
#
# Score < 0.5 → MILD / CONTROLLED ✅
# Score ≥ 0.5 → SEVERE / UNCONTROLLED ⚠️
#
# Run : py run_asthma_severity_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "asthma_severity_classifier.onnx")

print(f"\nLoading asthma_severity_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "SEVERE / UNCONTROLLED ⚠️" if score >= 0.5 else "MILD / CONTROLLED ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Asthma Severity Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Well controlled", "values": [0.1, 0.0, 0.1, 0.0, 0.2], "expected": "MILD"},
    {"label": "Severe asthmatic", "values": [0.9, 0.8, 0.9, 0.9, 0.8], "expected": "SEVERE"},
    {"label": "Moderate", "values": [0.5, 0.4, 0.5, 0.5, 0.5], "expected": "SEVERE"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: symptom_days_norm, night_wakings, rescue_inhaler_use, activity_limitation, trigger_exposure\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
