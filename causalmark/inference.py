"""Inference on an already prepared 256 x 256 RGB face crop."""
from importlib import import_module
import numpy as np
import cv2
import torch
from .core import joint_state, verify_checkpoint

def load_model(model_id, checkpoint, device="cpu"):
    spec = verify_checkpoint(model_id, checkpoint)
    module = import_module("causalmark.architectures." + spec["architecture"])
    cfg = spec["configuration"]
    model = module.CausalMarkNet(dimension=cfg["embedding_dimension"], rank=cfg["watermark_subspace_rank"], pretrained=False)
    # Only deserialize a checkpoint whose SHA256 exactly matches the trusted registry.
    # Prefer the restricted PyTorch loader; historical artifacts sometimes need
    # NumPy metadata unpickling. The verified original bytes are the trust boundary.
    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:
        import pickle
        if not isinstance(exc, pickle.UnpicklingError):
            raise
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved.get("configuration") is not None and saved["configuration"] != cfg:
        raise ValueError("Checkpoint configuration mismatch.")
    model.load_state_dict(saved["model"], strict=True)
    if cfg["v4_counterfactual_projection"] and not bool(model.wise_ready.item()):
        raise ValueError("V4 checkpoint does not have its fitted watermark basis.")
    return model.to(device).eval()

def image_tensor(path, device):
    from pathlib import Path
    img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Cannot decode input image.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape != (256, 256, 3):
        raise ValueError("Use a prepared 256 x 256 RGB face crop; resizing arbitrary images is not validated.")
    x = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).to(device).float().div_(255.0)
    mean = torch.tensor([.485,.456,.406], device=device).view(1,3,1,1)
    std = torch.tensor([.229,.224,.225], device=device).view(1,3,1,1)
    return x.sub_(mean).div_(std)

@torch.inference_mode()
def predict(model, path, device="cpu"):
    out = model.forward_all(image_tensor(path, device))
    fake = float(torch.sigmoid(out["auth_logits"]).item())
    wm = float(torch.sigmoid(out["watermark_logits"]).item())
    if not (np.isfinite(fake) and np.isfinite(wm)):
        raise ValueError("Non-finite model scores.")
    return {"fake_score": fake, "watermark_score": wm, "joint_state": joint_state(fake,wm), "threshold": 0.5, "scores_calibrated": False, "scope": "research use only; prepared face crops"}
