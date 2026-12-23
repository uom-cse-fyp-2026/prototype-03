#!/usr/bin/env python3
"""Check the VM CPU before the project Python and native runner are installed."""

import os
from pathlib import Path
import subprocess
import sys


def verify_hardware():
    machine = os.uname().machine.lower() if sys.platform == "linux" else ""
    if machine in {"x86_64", "amd64"}:
        required = {"avx2", "fma", "f16c", "bmi2"}
        feature_key = "flags"
    elif machine in {"aarch64", "arm64"}:
        required = {"fp", "asimd"}
        feature_key = "features"
    else:
        raise RuntimeError("Run native validation and experiments on x86-64 or AArch64 Linux")
    allowed = set(os.sched_getaffinity(0))
    flags = {}
    for block in Path("/proc/cpuinfo").read_text(encoding="utf-8").split("\n\n"):
        info = {key.strip().lower(): value.strip() for line in block.splitlines() if ":" in line
                for key, value in [line.split(":", 1)]}
        if "processor" in info:
            flags[int(info["processor"])] = set(info.get(feature_key, "").lower().split())
    missing = {cpu: sorted(required - flags.get(cpu, set())) for cpu in sorted(allowed)
               if required - flags.get(cpu, set())}
    if missing:
        details = "; ".join(f"CPU {cpu}: {', '.join(isa)}" for cpu, isa in missing.items())
        raise RuntimeError(f"Required CPU instruction sets are missing from the Linux affinity mask ({details})")
    return subprocess.check_output(["lscpu"], universal_newlines=True, env={**os.environ, "LC_ALL": "C"})


def report():
    print(verify_hardware(), flush=True)
    root = Path(__file__).resolve().parents[1]
    build = root / os.environ.get("NM_LLM_BUILD_DIR", "build/llm")
    binary = build / "bin/nm-llm"
    if binary.is_file():
        subprocess.run([str(binary), "--check-cpu"], check=True)


def main():
    try:
        report()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
