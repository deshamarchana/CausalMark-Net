from pathlib import Path
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]

def verify(root=ROOT):
    manifest=json.loads((root/"SHA256_manifest.json").read_text())
    for name, expected in manifest.items():
        path=root/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"File integrity failure: {name}")
    with (root/"results/publication/tables/Table02_Internal_Test_Comparison.csv").open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    held={r["model"]:float(r["joint_macro_f1_mean"]) for r in rows if r["regime"]=="HELDOUT_FAMILY"}
    findings=json.loads((root/"results/scientific_findings.json").read_text())
    v4=held["V4_EfficientNet_ForgeryPreserving"]
    for baseline,key in [("B06_EfficientNet_DualHead","v4_vs_b06_heldout_joint_f1"),("B07_EfficientNet_SpatialSpectral","v4_vs_b07_heldout_joint_f1")]:
        if not math.isclose(100*(v4-held[baseline]),findings[key]["difference_pp"],abs_tol=1e-7):
            raise ValueError(f"Inconsistent reported delta: {baseline}")
    return len(manifest)

if __name__=="__main__":
    print(f"PASS: {verify()} files verified; held-out joint F1 differences reconciled.")
