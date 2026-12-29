"""Refresh only explicitly approved release metadata after author/license edits."""
from pathlib import Path
import hashlib
import json
ROOT=Path(__file__).resolve().parents[1]
allowed={"README.md","LICENSE","LICENSE-STATUS.md","CITATION.cff","CITATION.cff.template"}
path=ROOT/"SHA256_manifest.json"
manifest=json.loads(path.read_text())
for name,digest in manifest.items():
    if name not in allowed:
        f=ROOT/name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
            raise SystemExit(f"Integrity failure outside editable release metadata: {name}")
for name in allowed:
    f=ROOT/name
    if f.is_file():
        manifest[name]=hashlib.sha256(f.read_bytes()).hexdigest()
    else:
        manifest.pop(name,None)
path.write_text(json.dumps(dict(sorted(manifest.items())),indent=2)+"\n",encoding="utf-8")
print("Release metadata hashes updated; research evidence unchanged.")
