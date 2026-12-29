# Release preparation verification

- Source archive SHA256 manifest checked: 175 files.
- Original 47 scripts parsed as Python and preserved byte-for-byte.
- Nine registered source scripts checked against their recorded SHA256.
- Portable architecture definitions compared structurally against all nine original source variants: PASS.
- Four standard-library static tests: PASS.
- Command-line help and model registry: PASS.
- Aggregate held-out macro F1 differences reconciled against the statistical report: PASS (see package verification command).
- Synthetic ML runtime test: NOT RUN here (PyTorch, torchvision, OpenCV unavailable). The included GitHub Actions workflow installs CPU dependencies and runs the test.
- Original trained checkpoint inference: NOT RUN here (checkpoints not distributed).
- Full training reproduction: NOT RUN here; requires the original Windows project and dataset access.
- Authorship, publication license and repository URL require owner confirmation before public release.
