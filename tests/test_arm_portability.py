"""Architecture contracts before running on physical ARM hardware."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import cpu_preflight
import llm_experiment as exp


class PortabilityTests(unittest.TestCase):
    def test_arm_checks_every_allowed_cpu_without_x86_isa(self):
        text = ("processor : 0\nFeatures : fp asimd aes crc32\nCPU part : 0xd03\n\n"
                "processor : 1\nFeatures : fp\nCPU part : 0xd08\n")
        with patch.object(cpu_preflight.sys, "platform", "linux"), \
                patch.object(cpu_preflight.os, "uname", return_value=SimpleNamespace(machine="aarch64")), \
                patch.object(cpu_preflight.os, "sched_getaffinity", return_value={0, 1}) as affinity, \
                patch.object(cpu_preflight.Path, "read_text", return_value=text), \
                patch.object(cpu_preflight.subprocess, "check_output", return_value="ARM CPU inventory") as lscpu:
            with self.assertRaisesRegex(RuntimeError, "CPU 1: asimd"):
                cpu_preflight.verify_hardware()
            lscpu.assert_not_called()
            affinity.return_value = {0}
            self.assertEqual(cpu_preflight.verify_hardware(), "ARM CPU inventory")

    def test_unsupported_cpu_profile_rejected(self):
        with patch.object(cpu_preflight.sys, "platform", "linux"), \
                patch.object(cpu_preflight.os, "uname", return_value=SimpleNamespace(machine="riscv64")):
            with self.assertRaisesRegex(RuntimeError, "x86-64 or AArch64"):
                cpu_preflight.verify_hardware()

    def test_heterogeneous_arm_architecture_fingerprinted_in_manifest(self):
        text = ("processor : 0\nFeatures : fp asimd\nCPU part : 0xd03\n\n"
                "processor : 1\nFeatures : fp asimd asimddp\nCPU part : 0xd08\n\n"
                "processor : 2\nFeatures : fp asimd\nCPU part : 0xd05\n")
        args = SimpleNamespace(model="qwen3-0.6b", threads=2, context=512)
        with patch.object(exp.os, "uname", return_value=SimpleNamespace(machine="aarch64")), \
                patch.object(exp.os, "sched_getaffinity", return_value={0, 1}), \
                patch.object(exp.Path, "read_text", return_value=text), \
                patch.object(exp, "sha_file", return_value="fixture-sha"):
            identity = exp.identity(args, {"deployment": "fixture-model"})
        self.assertEqual(identity["machine"], "aarch64")
        self.assertEqual(identity["cpu"]["affinity_features"], {
            "0": {"CPU part": "0xd03", "Features": "fp asimd"},
            "1": {"CPU part": "0xd08", "Features": "fp asimd asimddp"}})
        self.assertEqual(identity["affinity"], [0, 1])


if __name__ == "__main__":
    unittest.main()
