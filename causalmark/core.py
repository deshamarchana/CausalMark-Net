"""Lightweight registry and integrity functions (no ML dependencies)."""
from pathlib import Path
import hashlib
import json
from importlib.resources import files

def registry():
    return json.loads(files("causalmark").joinpath("checkpoints.json").read_text(encoding="utf-8"))

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def verify_checkpoint(model_id, checkpoint):
    spec = registry()[model_id]
    actual = sha256_file(checkpoint)
    if actual != spec["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA256 mismatch. Supply the original best.pt for this model and seed.")
    return spec

def joint_state(fake_score, watermark_score):
    return ("fake" if fake_score >= 0.5 else "authentic") + ("_watermarked" if watermark_score >= 0.5 else "_clean")
