import ast
import json
import hashlib
import unittest
from pathlib import Path
from causalmark.core import registry, joint_state, verify_checkpoint

ROOT=Path(__file__).resolve().parents[1]

class StaticTests(unittest.TestCase):
    def test_nine_frozen_models(self):
        self.assertEqual(len(registry()),9)
        self.assertEqual({x["configuration"]["seed"] for x in registry().values()},{42,123,2026})
    def test_states(self):
        self.assertEqual([joint_state(a,b) for a,b in [(0,0),(1,0),(0,1),(1,1)]],["authentic_clean","fake_clean","authentic_watermarked","fake_watermarked"])
        self.assertEqual(joint_state(.5,.5),"fake_watermarked")
    def test_hash_rejects_wrong_weights(self):
        with self.assertRaises(ValueError):
            verify_checkpoint(next(iter(registry())),ROOT/"README.md")
    def test_extracted_architecture_ast(self):
        names={"build_dct_filters","build_residual_filters","SpectralEncoder","CausalMarkNet"}
        for spec in registry().values():
            original=ROOT/"research/original/scripts"/spec["original_script"]
            self.assertEqual(hashlib.sha256(original.read_bytes()).hexdigest(),spec["original_script_sha256"])
            for file in [original,ROOT/"causalmark/architectures"/(spec["architecture"]+".py")]:
                nodes=[n for n in ast.parse(file.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
                sig=hashlib.sha256("\n".join(ast.dump(n,include_attributes=False) for n in nodes).encode()).hexdigest()
                self.assertEqual(sig,spec["architecture_ast_sha256"])
