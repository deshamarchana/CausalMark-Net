# CausalMark-Net

Research implementation for joint detection of facial manipulations and
watermark status, with a spatial-spectral backbone and forgery-preserving
feature projection. This repository contains an aggregate evidence release,
original historical sources, and a portable single-face-crop inference CLI.

## Results at a glance

| Held-out watermark families | B06 | B07 | V4 |
|---|---:|---:|---:|
| Internal joint macro F1 (%) | 40.22 | 75.63 | 74.06 |
| External joint macro F1 (%) | 39.47 | 61.15 | 59.25 |

V4 validation mechanism: 89.07% watermark contrast suppression, 99.18%
forgery contrast energy retention, 99.65% clean feature energy retention.
The V4 projection does not establish incremental classification superiority
over B07. Results are retrospective; external estimates are descriptive.

## Quick start (Python 3.10; run in repository root)

    python -m venv .venv
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    # Linux/macOS: source .venv/bin/activate
    python -m pip install -e .
    python -m causalmark models
    python scripts/verify_package.py

For CPU inference, install the pinned PyTorch/torchvision CPU builds then
the remaining dependencies:

    python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt

For the original NVIDIA CUDA 12.1 workflow instead:

    python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
    python -m pip install -r requirements.txt

Use the appropriate compatible driver/backend. The historical training used
PyTorch 2.4.1+cu121 on a Quadro P5200; the portable CLI supports CPU or CUDA.

### Run inference using an original frozen checkpoint

Copy the relevant best.pt from the original project only to your local
ignored checkpoints directory. Example for V4 seed 42 on the original PC
(the image path must be an actual prepared face crop):

    python -m causalmark verify-checkpoint --model-id V4_EfficientNet_ForgeryPreserving_seed42 --checkpoint "E:/CausalMark_Net/checkpoints/step27/V4_EfficientNet_ForgeryPreserving/best.pt"
    python -m causalmark infer --model-id V4_EfficientNet_ForgeryPreserving_seed42 --checkpoint "E:/CausalMark_Net/checkpoints/step27/V4_EfficientNet_ForgeryPreserving/best.pt" --image "path/to/prepared_face.png" --device cpu

Use --device cuda for GPU inference. The image must decode as a 256x256
face crop as in the research dataset; the tool deliberately refuses
arbitrary-resolution images. It returns two uncalibrated scores and the four
joint labels using the original 0.5 threshold. It does not decode watermark
payloads, determine provenance, or establish the authenticity of arbitrary
media. No model weights are bundled; all nine original checkpoints have
registry hashes and local relative paths.

## Research reproduction

- results/publication: 14 publication tables, 9 PNG and 9 PDF figures.
- results/evidence: additional aggregate comparisons and statistics.
- research/original: 47 original scripts, protocol configs and source notebook.
- research/source_provenance.json: original archive and original script hashes.
- causalmark/checkpoints.json: nine final model configurations and hashes.
- datasets/README.md: data acquisition restrictions.
- scripts/verify_package.py: file-integrity and key result reconciliation.
- tests/: static and optional runtime smoke tests.

See research/README.md for the original Windows workflow. Exact retraining
requires the original dataset access, split manifests and prerequisite reports.
The portable inference layer is not an end-to-end retraining pipeline and has
not been independently evaluated against the original prediction CSVs.

## Before public release

Review and confirm authorship, repository URL, and license; copy
CITATION.cff.template to CITATION.cff after filling in the verified metadata.
The current package intentionally does not grant an open-source license.
After making those release-metadata edits, run `python scripts/update_release_metadata.py`
and `python scripts/verify_package.py` before committing; all research artifacts
remain independently checked.
Do not upload raw datasets, predictions, checkpoints, credentials, or
personally identifying media. See LICENSE-STATUS.md.

## Upload

Create an empty GitHub repository named CausalMark-Net, initially private.
Extract this ZIP, open a terminal inside CausalMark-Net, then:

    git init
    git add .
    git commit -m "Initial CausalMark-Net research release"
    git branch -M main
    git remote add origin https://github.com/YOUR_USERNAME/CausalMark-Net.git
    git push -u origin main

Replace YOUR_USERNAME with the actual account. No repository has been
created or pushed by this package.
