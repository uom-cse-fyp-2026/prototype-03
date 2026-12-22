"""Run the AnyPrecision VM recipes serially inside one managed tmux job."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import llm_assets as assets
import multi_precision as multi


def setup():
    if "NM_ANYPREC_ROOT" not in os.environ:
        # Use a private checkout so setup never switches or syncs the user's sibling repo.
        repo = assets.DEPS / "anyprec-cpu"
        if not repo.exists():
            sibling = assets.ROOT.parent / "anyprec-cpu"
            if (sibling / ".git").exists() and subprocess.run(
                    ["git", "-C", sibling, "cat-file", "-e", assets.ANYPREC_REVISION],
                    stderr=subprocess.DEVNULL).returncode == 0:
                origin = sibling
            else:
                origin = "https://github.com/uom-cse-fyp-2026/anyprec-cpu.git"
            assets.run(["git", "clone", "--no-hardlinks", "--no-checkout", origin, repo])
            assets.run(["git", "-C", repo, "checkout", "--detach", assets.ANYPREC_REVISION])
        assets.run(["git", "-C", repo, "submodule", "update", "--init", "--recursive"])
        assets.check_anyprec_source(repo)
        uv = [sys.executable, "-m", "uv"]
        if not (repo / "uv.lock").is_file():
            assets.run([*uv, "lock"], cwd=repo)
        assets.run([*uv, "sync", "--locked", "--group", "pilot"], cwd=repo,
                   env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(repo / ".venv")})
    repo = assets.anyprec_root()
    assets.check_anyprec_source(repo)
    python = repo / ".venv/bin/python"
    if not python.is_file():
        raise FileNotFoundError(f"Missing pilot Python at {python}. Check NM_ANYPREC_ROOT.")
    assets.run(["/usr/bin/python3", "tests/test_jobs.py"])
    assets.run([sys.executable, "tests/test_llm_workflow.py"])
    assets.run(["bash", "./nm", "llm-multi", "validate"])
    assets.run([python, "-B", "tests/test_anyprec_export.py"])


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("task", choices=("setup", "quick", "full", "compare", "all", "resume"))
    parser.add_argument("--profile", choices=multi.PROFILES)
    parser.add_argument("--results", type=Path)
    suite, extra = parser.parse_known_args(argv)
    if suite.profile and suite.task != "compare":
        parser.error("--profile is only for ap-compare. Use ap-quick or ap-full for one backend.")
    if any(arg.split("=")[0] == "--weight-backend" for arg in extra):
        parser.error("The recipe selects the weight backend")
    native = multi.parser()
    native.allow_abbrev = False
    args = native.parse_args(["quick", *extra])
    if args.include_contention or args.include_transition or args.condition != "idle":
        parser.error("AnyPrecision VM suites use idle workloads only")
    if args.precision:
        parser.error("Use just ap force --precision NAME for one precision")
    root = suite.results or assets.ROOT / "results" / "anyprec" / args.model
    return suite, args, root, extra


def combine(directory, backends):
    # Preserve every row, including the stock and full-model controls from both runs.
    output = directory / "comparison.csv"
    with output.with_suffix(".csv.tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for backend in backends:
            with (directory / backend / "summary.csv").open(newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                if writer is None:
                    writer = csv.DictWriter(stream, ["weight_backend", *reader.fieldnames])
                    writer.writeheader()
                for row in reader:
                    writer.writerow({"weight_backend": backend, **row})
    Path(stream.name).replace(output)
    print(f"Combined results saved in {output}")


def experiment(profile, directory, backends, extra, cpu_list, legacy_directory=None):
    first = None
    for backend in backends:
        target = directory / backend
        flags = ["--weight-backend", backend, "--profile", profile, "--results", target,
                 "--measure-preparation", *extra]
        if legacy_directory and not (target / "manifest.json").exists():
            legacy = legacy_directory / backend
            if (legacy / "manifest.json").is_file():
                flags.extend(["--reuse-idle-from", legacy])
        if first and not cpu_list:
            flags.extend(["--cpu-list", ",".join(map(str, first["identity"]["affinity"]))])
        print(f"Running {backend} {profile} in {target}", flush=True)
        # Quick performs its own checkpoint validation. Full fits a different parent.
        if profile == "full":
            assets.run(["bash", "./nm", "llm-multi", "validate-model", *flags])
        assets.run(["bash", "./nm", "llm-multi", profile, *flags])
        manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        if first is not None:
            if (first["identity"]["affinity"] != manifest["identity"]["affinity"] or
                    first["corpus_sha256"] != manifest["corpus_sha256"] or first["split_ids"] != manifest["split_ids"]):
                raise ValueError("Backend runs used different CPUs, corpus or prompts. Cannot combine them.")
        first = manifest
    if len(backends) > 1:
        combine(directory, backends)


def main(argv):
    suite, args, root, extra = options(argv)
    if suite.task in ("setup", "all"):
        setup()
    if suite.task == "setup":
        return
    if suite.task == "resume" and not any((path / "quick/anyprec/manifest.json").is_file()
                                         for path in (root, root / "idle-only")):
        raise ValueError(f"No quick AnyPrecision run under {root}. Check --results or start with just ap-all.")
    if suite.task in ("all", "resume"):
        profiles = ("quick", "full")
    elif suite.task == "compare":
        profiles = (suite.profile or "quick",)
    else:
        profiles = (suite.task,)
    backends = ("anyprec",) if suite.task in ("quick", "full") else ("anyprec", "ggml")
    for profile in profiles:
        legacy = root / profile if suite.task == "resume" else None
        experiment(profile, root / "idle-only" / profile, backends, extra, args.cpu_list, legacy)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
