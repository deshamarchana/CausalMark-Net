"""Synthetic shape, projection and strict state-dict tests; no real checkpoint/data."""
import unittest
import importlib.util

HAS_TORCH=all(importlib.util.find_spec(x) is not None for x in ("torch","torchvision","cv2","numpy"))

@unittest.skipUnless(HAS_TORCH,"ML dependencies absent")
class RuntimeTests(unittest.TestCase):
    def test_three_architectures(self):
        import torch
        from causalmark.architectures import b06,b07,v4
        torch.set_num_threads(2)
        x=torch.zeros(1,3,256,256)
        for module in (b06,b07,v4):
            model=module.CausalMarkNet(pretrained=False).eval()
            clone=module.CausalMarkNet(pretrained=False).eval()
            clone.load_state_dict(model.state_dict(),strict=True)
            with torch.inference_mode():
                out=clone.forward_all(x)
            self.assertEqual(out["auth_logits"].numel(),1)
            self.assertEqual(out["watermark_logits"].numel(),1)
            self.assertTrue(torch.isfinite(out["auth_logits"]).all())
            self.assertTrue(torch.isfinite(out["watermark_logits"]).all())
            if module is v4:
                with torch.no_grad():
                    clone.watermark_basis.copy_(torch.eye(192,16))
                    clone.wise_ready.fill_(True)
                z=torch.ones(1,192)
                projected,gates=clone.project(z)
                self.assertTrue((projected[:,:16]<z[:,:16]).all())
                self.assertTrue(torch.equal(projected[:,16:],z[:,16:]))
