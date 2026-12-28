import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import qep
from qep_assets import QEP_ABI, load_qep_package
from llm_assets import sha_file

try:
    import numpy as np
except ImportError:
    np=None


@unittest.skipIf(np is None,"NumPy is optional in experiment toolchain")
class Math(unittest.TestCase):
    def test_damped_correction_for_both_dual_and_primal_systems(self):
        rng=np.random.default_rng(17)
        for n,d in ((8,16),(24,8)):
            z=rng.normal(size=(n,d))
            x=z+z@rng.normal(size=(d,d))*.04
            c,ridge=qep.correction_map(x,z,.01)
            exact=(x-z).T@z@np.linalg.inv(z.T@z+ridge*np.eye(d))
            np.testing.assert_allclose(c,exact,rtol=1e-5,atol=1e-6)
            w=rng.normal(size=(5,d)).astype(np.float32)
            zero=qep.corrected_weights(w,c,0)
            np.testing.assert_array_equal(zero,w)
            target=x@w.T
            self.assertLess(qep.relative_error(z@qep.corrected_weights(w,c,.5).T,target),
                            qep.relative_error(z@w.T,target))

    def test_capture_rejects_missing_and_duplicate_layers(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"capture.bin"
            records=b"".join(struct.pack("<IIff",n,l,1.,2.) for n in range(2) for l in (0,1))
            p.write_bytes(qep.MAGIC+struct.pack("<II",2,2)+records)
            c=qep.read_capture(p,2,2,2)
            np.testing.assert_array_equal(qep.paired_layer(c,0),[[1,2],[1,2]])
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                qep.read_capture(p,2,2,2)
            records=b"".join(struct.pack("<IIff",n,0,1.,2.) for n in range(2) for l in (0,1))
            p.write_bytes(qep.MAGIC+struct.pack("<II",2,2)+records)
            with self.assertRaisesRegex(ValueError,"duplicate"):
                qep.read_capture(p,2,2,2)


class Package(unittest.TestCase):
    def test_stock_hash_and_all_assets_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            r=Path(td)
            original=r/"original"
            original.write_bytes(b"stock")
            names={"deployment-qep.gguf","wfp32.gguf","w8.gguf","w6.gguf","w3.gguf","w2.gguf"}
            for n in names: (r/n).write_text(n)
            manifest=dict(schema=QEP_ABI,model="fixture",id="fixture",stock_sha256=sha_file(original),
                          assets={n:sha_file(r/n) for n in names})
            (r/"qep-package.json").write_text(json.dumps(manifest))
            self.assertEqual(load_qep_package(r,"fixture",original)[0],r/"deployment-qep.gguf")
            (r/"w6.gguf").write_text("tamper")
            with self.assertRaisesRegex(ValueError,"hash differs"):
                load_qep_package(r,"fixture",original)
