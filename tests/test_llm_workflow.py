#!/usr/bin/env python3
"""Regression checks for the model-selection and frozen-guard contracts."""

import contextlib
import io
import json
import runpy
from pathlib import Path
from enum import IntEnum
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import llm_assets as assets
import llm_experiment as experiment
import multi_precision as multi
import experiment_cpu as cpu
import cpu_preflight
import anyprec_vm as vm


class AnyPrecisionVM(unittest.TestCase):
    def test_all_runs_serially_and_compares_matched_cpus(self):
        calls = []

        def record(command):
            values = multi.parser().parse_args(list(map(str, command[3:])))
            calls.append((values.command, values.profile, values.weight_backend))
            self.assertTrue(values.allow_busy_cpus)
            self.assertEqual(values.threads, 2)
            self.assertEqual(values.cpu_list, "3,5" if values.weight_backend == "ggml" else None)
            target = values.results
            target.mkdir(parents=True, exist_ok=True)
            (target / "manifest.json").write_text(json.dumps({
                "identity": {"affinity": [3, 5]}, "corpus_sha256": "same", "split_ids": {"fit": ["a"]}}))
            (target / "summary.csv").write_text("mode,ppl\nmulti-scored,12\n")

        with tempfile.TemporaryDirectory() as tmp, patch.object(vm, "setup") as setup, \
                patch.object(assets, "run", side_effect=record), contextlib.redirect_stdout(io.StringIO()):
            vm.main(["all", "--results", tmp, "--threads", "2", "--allow-busy-cpus"])
            setup.assert_called_once_with()
            self.assertEqual(calls, [
                ("quick", "quick", "anyprec"), ("quick", "quick", "ggml"),
                ("validate-model", "full", "anyprec"), ("full", "full", "anyprec"),
                ("validate-model", "full", "ggml"), ("full", "full", "ggml")])
            for profile in ("quick", "full"):
                self.assertEqual((Path(tmp) / "idle-only" / profile / "comparison.csv").read_text().splitlines(), [
                    "weight_backend,mode,ppl", "anyprec,multi-scored,12", "ggml,multi-scored,12"])

    def test_resume_skips_setup_and_continues_both_profiles(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(vm, "setup") as setup, \
                patch.object(vm, "experiment") as experiment_run:
            args = ["resume", "--results", tmp, "--threads", "8"]
            with self.assertRaisesRegex(ValueError, "No quick AnyPrecision"):
                vm.main(args)
            manifest = Path(tmp) / "quick/anyprec/manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("{}")
            vm.main(args)
            setup.assert_not_called()
            self.assertEqual([call.args for call in experiment_run.call_args_list],
                             [(profile, Path(tmp) / "idle-only" / profile, ("anyprec", "ggml"), ["--threads", "8"], None, Path(tmp) / profile)
                              for profile in ("quick", "full")])

    def test_profiles_do_not_inject_cpu_contention(self):
        for profile in multi.PROFILES.values():
            self.assertEqual(profile["conditions"], ["idle"])
            conditions, fit = multi.calibration_workloads(profile)
            self.assertEqual(conditions, ["idle"])
            self.assertEqual(fit, [(0, "clean"), (0, "spike"), (0, "mixed")])
            self.assertEqual((len(fit) + len(conditions) * len(multi.STRESSES)) * 29, 174)
        for flag in ("--include-contention", "--include-transition"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                vm.options(["resume", flag])

    def test_failed_stage_stops_suite(self):
        with patch.object(assets, "run", side_effect=RuntimeError("failure")) as run, \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "failure"):
            vm.main(["compare", "--profile", "full"])
        run.assert_called_once()

    def test_suite_rejects_backend_override(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            vm.options(["quick", "--weight-backend=ggml"])


class CPUPreflight(unittest.TestCase):
    def test_preflight_entry_point_works_before_python_bootstrap(self):
        script = multi.__file__
        with patch.object(sys, "argv", [script, "check-cpu"]), \
                patch.object(sys, "version_info", (3, 6)), \
                patch.object(cpu_preflight, "report") as report:
            with self.assertRaises(SystemExit) as result:
                runpy.run_path(script, run_name="__main__")
        self.assertEqual(result.exception.code, 0)
        report.assert_called_once_with()

    def test_all_cpus_in_guest_affinity_need_the_required_flags(self):
        cpuinfo = ("processor : 0\nflags : avx2 fma f16c bmi2\n\n"
                   "processor : 1\nflags : avx2 fma f16c\n")
        with patch.object(cpu_preflight.sys, "platform", "linux"), \
                patch.object(cpu_preflight.os, "uname", return_value=SimpleNamespace(machine="x86_64"), create=True), \
                patch.object(cpu_preflight.os, "sched_getaffinity", return_value={0, 1}, create=True) as affinity, \
                patch.object(cpu_preflight.Path, "read_text", return_value=cpuinfo), \
                patch.object(cpu_preflight.subprocess, "check_output", return_value="guest CPU inventory") as lscpu:
            with self.assertRaisesRegex(RuntimeError, "CPU 1: bmi2"):
                cpu_preflight.verify_hardware()
            lscpu.assert_not_called()
            affinity.return_value = {0}
            self.assertEqual(cpu_preflight.verify_hardware(), "guest CPU inventory")


class AssetInstallation(unittest.TestCase):
    def test_pip_retries_interrupted_downloads_with_the_same_arguments(self):
        interrupted = SimpleNamespace(stdout=["ProtocolError: BrokenPipeError(32, 'Broken pipe')\n"],
                                      wait=lambda: 2)
        success = SimpleNamespace(stdout=["Successfully installed fixture-package\n"], wait=lambda: 0)
        with patch.object(assets.subprocess, "Popen", side_effect=map(contextlib.nullcontext, [interrupted, success])) as pip, \
                patch.object(assets.time, "sleep") as sleep, contextlib.redirect_stderr(io.StringIO()) as output:
            assets.install_packages("python", "fixture-package==1.0")
        self.assertEqual(pip.call_count, 2)
        self.assertEqual(pip.call_args_list[0], pip.call_args_list[1])
        sleep.assert_called_once_with(1)
        self.assertIn("Broken pipe", output.getvalue())
        self.assertIn("Retrying install (2/3)", output.getvalue())

    def test_pip_preserves_non_network_failures_without_retrying(self):
        failed = SimpleNamespace(stdout=["ERROR: No matching distribution found\n"], wait=lambda: 1)
        with patch.object(assets.subprocess, "Popen", return_value=contextlib.nullcontext(failed)) as pip, \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(assets.subprocess.CalledProcessError):
                assets.install_packages("python", "fixture-package==1.0")
        pip.assert_called_once()


class ModelSelection(unittest.TestCase):
    def test_build_publishes_prefetch_work_only_for_distinct_selected_models(self):
        for flags, expected in (
            ([], []),
            (["--model", "qwen3-4b"], ["qwen3-4b"]),
            (["--model", "qwen3-8b", "--model", "mistral-7b-v0.3", "--model", "qwen3-8b"],
             ["qwen3-8b", "mistral-7b-v0.3"]),
        ):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as directory:
                args = assets.parser().parse_args(["build", *flags])
                child = MagicMock()
                child.wait.return_value = 0
                with patch.object(assets, "DEPS", Path(directory)), \
                     patch.object(assets, "locked", return_value=contextlib.nullcontext()), \
                     patch.object(assets, "source_tree", return_value=Path(directory) / "llama"), \
                     patch.object(assets, "model_python", return_value=Path("/bin/python")), \
                     patch.object(assets.subprocess, "Popen", return_value=child) as launch, \
                     patch.object(assets, "run") as compiler:
                    assets.build(args)
                    self.assertEqual(compiler.call_count, 2)
                    if expected:
                        self.assertEqual(launch.call_args.args[0][3:], expected)
                    else:
                        launch.assert_not_called()

    @patch.object(experiment.os, "sched_getaffinity", return_value=set(range(8)), create=True)
    def test_run_rejects_missing_unknown_or_repeated_model(self, _affinity):
        for flags in ([], ["--model", "uncatalogued"], ["--model", "qwen3-4b", "--model", "qwen3-8b"]):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                experiment.parser().parse_args(["run", *flags])
        args = experiment.parser().parse_args(["generate", "--model", "mistral-7b-v0.3", "--prompt", "hello"])
        self.assertEqual(args.max_new_tokens, 64)

    def test_model_snapshot_validates_each_required_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            model = assets.MODELS["mistral-7b-v0.3"]
            (target / "config.json").write_text(json.dumps({"architectures": [model["architecture"]],
                "hidden_size": model["hidden"], "intermediate_size": model["intermediate"],
                "num_hidden_layers": model["layers"]}))
            for name in model["tokenizer"]:
                (target / name).write_bytes(b"fixture")
            (target / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
                "first": "shard-a.safetensors", "second": "shard-b.safetensors"}}))
            (target / "shard-a.safetensors").write_bytes(b"fixture")
            with self.assertRaises(FileNotFoundError):
                assets.validate_snapshot(target, "mistral-7b-v0.3")
            (target / "shard-b.safetensors").write_bytes(b"fixture")
            assets.validate_snapshot(target, "mistral-7b-v0.3")


class QuantizationGuard(unittest.TestCase):
    def test_guard_maximizes_acceptable_coverage_without_false_safe(self):
        def row(risk, residual, error):
            return dict(peak_rms=risk, a8_residual=residual, relative_error=error, a8_us=35,
                        fp32_us=100, decision_us=4, prepare_us=5, layer=0, projection=0)
        safe, unsafe = row(3, .01, .02), row(6, .05, .15)
        rows = [safe] * 40 + [unsafe] * 40
        guard = experiment.fit_guard(rows, [])
        scores = experiment.guard_results(rows, [{"layer": 0, "projection": 0, **guard}])
        self.assertTrue(guard["enabled"])
        self.assertAlmostEqual(guard["normal_ratio"], .44)
        self.assertEqual(scores["accepted"], 40)
        self.assertEqual(scores["false_safe"], 0)
        self.assertEqual(scores["false_fallback"], 0)
        self.assertFalse(experiment.fit_guard([safe] * 31, [])["enabled"])


class MultiPrecisionPolicy(unittest.TestCase):
    def observations(self):
        return [dict(case=f"prompt-{i // 8}", token=i % 8, peak_rms=2 + i / 8,
                     weight_error=.02 + i / 1000, activation_error=.01, joint_error=.04 + (i % 3) / 100,
                     kernel_us=20, dispatch_us=2, prepare_us=3)
                for i in range(16)]

    def test_policy_requires_distinct_samples_and_prices_full_preparation(self):
        rows = self.observations()
        self.assertIsNone(multi.policy_point(rows[:8] * 4, rows))
        policy = multi.policy_point(rows, rows)
        self.assertEqual(policy["cost_us"], 28)
        slope, intercept = policy["models"]["joint_error"]
        for row in rows:
            upper = max(0, slope * row["peak_rms"] + intercept) + policy["margin"]
            self.assertGreaterEqual(upper + 1e-12, row["joint_error"])
        line, item = multi.policy_text("host-key", [
            dict(policy, layer=12, projection=1, hardware=0, precision="w3-a4")], 18, "peak_rms", .1).splitlines()
        self.assertEqual(line, "nm-multi-v3 host-key 18 peak_rms 0.1")
        self.assertEqual(item.split()[:5], ["12", "1", "w3-a4", "0", "16"])
        self.assertEqual(len(item.split()), 18)

    def test_stock_projection_cost_does_not_double_count_activation_packing(self):
        rows=[{**r,"projection_wall_us":24,"residual_quant_us":5} for r in self.observations()]
        point=multi.policy_point(rows,rows,q8k_layout=True,stock_executor=True)
        self.assertEqual(point["cost_us"],24)
        self.assertEqual(point["prepare_us"],0)

    def test_selected_prompt_sets_are_disjoint(self):
        for profile in multi.PROFILES.values():
            groups = multi.prompt_splits(profile, 4533)
            self.assertEqual(groups, multi.prompt_splits(profile, 4533))
            self.assertEqual(len(groups["fit"]), profile["calibration_prompts"])
            self.assertEqual(len(groups["validation"]), profile["validation_prompts"])
            self.assertEqual(len(groups["evaluation"]), profile["evaluation_prompts"])
            ids = [{r["id"] for r in rows} for rows in groups.values()]
            self.assertEqual(sum(map(len, ids)), len(set.union(*ids)))

    def test_infeasibility_and_deterministic_ties(self):
        candidates = [
            dict(feature="peak_rms", k=5, estimated_projection_us=10, replay_feasible=True,
                 native_feasible=True, native_decode_us=20),
            dict(feature="peak_rms", k=1, estimated_projection_us=10, replay_feasible=True,
                 native_feasible=True, native_decode_us=20),
            dict(feature="a8_residual", k=1, estimated_projection_us=8, replay_feasible=False,
                 native_feasible=False, native_decode_us=12),
        ]
        self.assertEqual([r["k"] for r in multi.replay_rank(candidates)], [1, 5])
        self.assertEqual(multi.final_rank(candidates)["k"], 1)
        self.assertIsNone(multi.final_rank(candidates[2:]))
        self.assertEqual(multi.replay_rank(candidates[2:]), [])


class ExperimentCPU(unittest.TestCase):
    settings = dict(min_memory_mib=1024, max_idle_busy=.2, max_steal=.05, max_external=.1)
    topology = {i: dict(node=0, socket=0, core=i // 2, siblings=[i - i % 2, i - i % 2 + 1])
                for i in range(6)}

    def test_import_checks_experiment_and_cpu_identity(self):
        rules = json.loads((assets.ROOT / "configs/idle-probe-compat.json").read_text())
        old = dict(git_head=rules["from_commit"], workflow_sha256={**rules["before"], "runner.cpp": "same"},
                   binary_sha256="runner", affinity=[0, 2])
        current = dict(old, git_head="updated", workflow_sha256={**old["workflow_sha256"], **rules["after"]})
        prior = dict(identity=old, cpu_settings=self.settings, seed=42,
                     profile_settings={"conditions": ["idle", "contended"]})
        now = dict(prior, identity=current, profile_settings={"conditions": ["idle"]})
        multi.check_idle_source(prior, now)
        for bad in [dict(now, seed=12), dict(now, cpu_settings=dict(self.settings, max_external=.11)),
                    dict(now, identity=dict(current, binary_sha256="other")),
                    dict(now, identity=dict(current, affinity=[0, 4])),
                    *[dict(now, identity=dict(current, workflow_sha256={**current["workflow_sha256"], file: "edited"}))
                      for file in current["workflow_sha256"]]]:
            with self.assertRaisesRegex(ValueError, "Incompatible idle probe source"):
                multi.check_idle_source(prior, bad)

    def test_import_only_verified_idle_probes_and_recheck_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "old"
            previous = {"seed": 42}
            args = SimpleNamespace(reuse_idle_from=source, results=Path(tmp) / "new", policy_key="new",
                                   cpus=[0], threads=1, context=512, cpu_settings=self.settings,
                                   model="qwen3-0.6b", configurations=["w4-a8"])
            requests = [experiment.request("fixture", "input")]
            directory = source / "calibration"
            good = "fit-w4-a8-idle-clean"
            old = SimpleNamespace(**{**vars(args), "policy_key": multi.experiment_key(previous)})

            def fake_run(args, command, stream, errors, record):
                stream.write("case\tfixture\tidle\t0\nresult\tfixture\t" +
                             "0\t" * len(experiment.RESULT_FIELDS) + "00\n")
                assets.atomic_json(record, {"cpus": [0], "attempts": [{"accepted": True}]})
                return SimpleNamespace(returncode=0)

            args.results.mkdir()
            with patch.object(cpu, "monitored_run", side_effect=fake_run) as launch, contextlib.redirect_stderr(io.StringIO()):
                for label in (good, "fit-w4-a8-contended-clean", "fit-w4-a8-idle-spike", "fit-w4-a8-idle-mixed"):
                    experiment.native(old, directory, label, "model", "multi-probe", requests)
                (directory / "fit-w4-a8-idle-spike.tsv").write_text("damaged")
                assets.atomic_json(directory / "fit-w4-a8-idle-mixed-cpu.json",
                                   {"cpus": [0], "attempts": [{"accepted": False}]})
                multi.import_idle_probes(args, previous)
                target = args.results / "calibration"
                self.assertEqual([p.stem for p in target.glob("*.tsv")], [good])
                launch.reset_mock()
                experiment.native(args, target, good, "model", "multi-probe", requests)
                launch.assert_not_called()
                experiment.native(args, target, good, "model", "multi-probe", [experiment.request("fixture", "changed")])
                launch.assert_called_once()
                self.assertEqual(json.loads((directory / f"{good}.json").read_text())["experiment"], old.policy_key)

    def test_strict_recovery_rechecks_frozen_cpus_and_only_accepts_clean_retry(self):
        settings = dict(self.settings, interval=.5, retries=2, bad_intervals=3)
        args = SimpleNamespace(cpus=[0], threads=1, cpu_information=dict(topology=self.topology),
                               cpu_settings=settings, cpu_recovery_seconds=7200)
        child = MagicMock(returncode=0)
        child.wait.side_effect = ([cpu.subprocess.TimeoutExpired("runner", .5)] * 3 + [0]) * 4
        flags = [{"reasons": ["external_smt_sibling"]}] * 9 + [{"reasons": []}] * 3
        with tempfile.TemporaryDirectory() as tmp, patch.object(cpu, "wait_for_allocation") as preflight, \
                patch.object(cpu.time, "sleep") as sleep, patch.object(cpu.subprocess, "Popen") as launch, \
                patch.object(cpu, "snapshot", side_effect=lambda: {"time": cpu.time.monotonic()}), \
                patch.object(cpu, "task_sample", return_value={"ticks": 1, "tasks": {}}), \
                patch.object(cpu, "interference", side_effect=flags), patch.object(cpu, "log") as log:
            record = Path(tmp) / "validation-w4-a8-contended-mixed-cpu.json"
            launch.return_value.__enter__.return_value = child
            preflight.side_effect = [([0], [])] * 3 + [cpu.AllocationTimeout("busy"), ([0], [])]
            result = cpu.monitored_run(args, ["runner"], io.StringIO(), io.StringIO(), record)
            self.assertEqual(result.returncode, 0)
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [30, 60])
            self.assertTrue(all(call.args[3] == [0] for call in preflight.call_args_list))
            self.assertEqual(launch.call_count, 4)
            attempts = json.loads(record.read_text())["attempts"]
            self.assertEqual([item["accepted"] for item in attempts], [False] * 4 + [True])
            self.assertEqual(attempts[3]["reason"], "preflight_timeout")
            self.assertIn("external_smt_sibling=3", str(log.call_args_list))

    def test_recovery_is_bounded_and_does_not_retry_invalid_cpu_lists(self):
        with patch.object(cpu.time, "monotonic", side_effect=[0, 31]), patch.object(cpu.time, "sleep") as sleep, patch.object(cpu, "log"):
            recovery = cpu.CPURecovery("batch", 90)
            recovery.pause("resource_interference")
            with self.assertRaisesRegex(RuntimeError, "cooldown"):
                recovery.pause("resource_interference")
            sleep.assert_called_once_with(30)
        args = SimpleNamespace(cpu_recovery_seconds=7200, cpu_information={}, cpu_settings={}, threads=1)
        with patch.object(cpu, "wait_for_allocation", side_effect=ValueError("invalid CPUs")) as check:
            with self.assertRaisesRegex(ValueError, "invalid CPUs"):
                cpu.initial_allocation(args, [0])
            check.assert_called_once()

    def test_cpu_selection_respects_allowed_mask_and_busy_sibling(self):
        information = dict(topology=self.topology, allowed=[0, 2, 3, 4])
        activity = {i: dict(busy=.04, steal=0) for i in range(6)}
        activity[1]["busy"] = .75
        samples = [dict(activity=activity, memory_mib=2000)] * 3
        self.assertEqual(cpu.choose(information, samples, self.settings, 2), [2, 4])
        self.assertIsNone(cpu.choose(information, samples, self.settings, 2, [0, 2]))
        with self.assertRaisesRegex(ValueError, "allowed affinity"):
            cpu.choose(information, samples, self.settings, 2, [1, 2])

    def test_process_cpu_time_accounts_for_controlled_contention(self):
        before = dict(time=1, cpu={2: (0, 0, 0), 3: (0, 0, 0)})
        after = dict(time=2, cpu={2: (85, 15, 0), 3: (0, 100, 0)}, memory_mib=1500)
        with patch.object(cpu.os, "sysconf", return_value=100, create=True):
            own = cpu.interference(before, after, [2], 83, self.topology, self.settings)
            external = cpu.interference(before, after, [2], 60, self.topology, self.settings)
        self.assertEqual(own["reasons"], [])
        self.assertEqual(external["reasons"], ["external_cpu"])

    def test_best_effort_allocation_skips_preflight_and_respects_affinity(self):
        information = dict(topology=self.topology, allowed=[0, 2, 3, 4])
        settings = dict(self.settings, allow_busy=True)
        with patch.object(cpu, "observations") as observations:
            self.assertEqual(cpu.wait_for_allocation(information, settings, 3), ([0, 2, 4], []))
            self.assertEqual(cpu.wait_for_allocation(information, settings, 4), ([0, 2, 3, 4], []))
            self.assertEqual(cpu.wait_for_allocation(information, settings, 2, [2, 3]), ([2, 3], []))
            with self.assertRaisesRegex(ValueError, "allowed affinity"):
                cpu.wait_for_allocation(information, settings, 2, [1, 2])
        observations.assert_not_called()

    def test_best_effort_records_contention_and_still_enforces_worker_affinity(self):
        strict = dict(self.settings, bad_intervals=3)
        best_effort = dict(strict, allow_busy=True)
        noisy = [{"reasons": ["external_cpu", "external_smt_sibling", "steal"]}] * 3
        self.assertEqual(cpu.rejection_reason(noisy, False, strict), "resource_interference")
        self.assertIsNone(cpu.rejection_reason(noisy, False, best_effort))
        self.assertIsNone(cpu.rejection_reason([], True, best_effort))
        self.assertEqual(cpu.rejection_reason([{"reasons": ["worker_affinity"]}], False, best_effort),
                         "worker_affinity")
        self.assertTrue(multi.parser().parse_args(["quick", "--allow-busy-cpus"]).allow_busy_cpus)


class AllLayerModel(unittest.TestCase):
    model = assets.MODELS["qwen3-0.6b"]

    def test_catalog_and_variant_memory(self):
        self.assertEqual((self.model["layers"], self.model["hidden"], self.model["intermediate"]), (28, 1024, 3072))
        self.assertEqual(self.model["projections"], list(range(28)))
        self.assertTrue(self.model["all_layers"])
        self.assertEqual(len(list(assets.projection_names(self.model))), 56)
        self.assertEqual(multi.parser().parse_args(["quick"]).model, "qwen3-0.6b")
        layouts = {
            "wfp32": ("f32", 1, 4), "w8": ("q8_0", 32, 34), "w6": ("q6_K", 256, 210),
            "w4": ("q4_K", 256, 144), "w3": ("q3_K", 256, 110), "w2": ("q2_K", 256, 84),
        }
        memory = multi.weight_memory(self.model, layouts)
        self.assertEqual(memory["formats"]["wfp32"]["payload_bytes"], 672 * multi.MIB)
        self.assertEqual(memory["additional_payload_bytes"], 1169817600)
        self.assertLess(memory["additional_payload_bytes"], 1536 * multi.MIB)
        deployment = {"assets": {"deployment-q4.gguf": {"sha256": "test-deployment"}}}
        recipe = assets.variant_recipe("qwen3-0.6b", deployment)
        self.assertEqual(recipe["layers"], list(range(28)))
        self.assertEqual((recipe["hidden"], recipe["ffn"]), (1024, 3072))
        self.assertNotEqual(recipe, assets.variant_recipe("qwen3-4b", deployment))

    def test_anyprec_parent_is_accounted_once(self):
        self.assertEqual(multi.parser().parse_args(["quick"]).weight_backend, "ggml")
        args = multi.parser().parse_args(["quick", "--weight-backend", "anyprec"])
        self.assertEqual(args.weight_backend, "anyprec")
        memory = multi.anyprec_memory(self.model)
        self.assertEqual(set(memory["formats"]), {"wfp32", "parent"})
        self.assertEqual(memory["formats"]["parent"]["payload_bytes"], 56 * 3072 * (1024 + 1008))
        self.assertEqual(memory["additional_payload_bytes"], 672 * multi.MIB + 56 * 3072 * 2032)
        self.assertEqual(memory["prefix_bytes_per_matrix"]["w5"], 3072 * (640 + 64))
        self.assertTrue(multi.policy_text("key", [], 1, "peak_rms", .1, "anyprec").startswith("nm-multi-v3-anyprec "))

    def test_snapshot_checks_checkpoint_metadata_and_every_projection(self):
        model = {**self.model, "hidden": 8, "intermediate": 4}
        with tempfile.TemporaryDirectory() as directory, patch.dict(assets.MODELS, {"test-all": model}):
            root = Path(directory)
            config = {**model["checkpoint"], "architectures": [model["architecture"]],
                      "hidden_size": 8, "intermediate_size": 4, "num_hidden_layers": 28}
            (root / "config.json").write_text(json.dumps(config))
            for filename in model["tokenizer"]:
                (root / filename).write_bytes(b"fixture")
            names = [name for name, _ in assets.projection_names(model)]

            def write_file(selected):
                data = {name: {"shape": [4, 8], "dtype": "BF16", "data_offsets": [i * 64, (i + 1) * 64]}
                        for i, name in enumerate(selected)}
                header = json.dumps(data).encode()
                (root / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") +
                                                         header + bytes(64 * len(selected)))

            write_file(names)
            assets.validate_snapshot(root, "test-all")
            write_file(names[:-1])
            with self.assertRaisesRegex(ValueError, r"layers\.27\.mlp\.gate_proj"):
                assets.validate_snapshot(root, "test-all")
            config["head_dim"] = 64
            (root / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "head_dim"):
                assets.validate_snapshot(root, "test-all")

    def test_coverage_rejects_duplicate_missing_and_prefill_records(self):
        args = SimpleNamespace(model="qwen3-0.6b")
        cases = [{"case": "probe", "decode_steps": 2}]
        ops = [{"case": "probe", "token": token, "layer": layer, "projection": projection}
               for token in (0, 1) for layer in range(28) for projection in (0, 1)]
        multi.verify_coverage(args, "probe", cases, ops)
        with self.assertRaisesRegex(ValueError, "expected 56"):
            multi.verify_coverage(args, "probe", cases, ops[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            multi.verify_coverage(args, "probe", cases, [*ops[:-1], ops[0]])
        with self.assertRaisesRegex(ValueError, "unexpected"):
            multi.verify_coverage(args, "probe", cases, [*ops, {**ops[0], "token": -1}])

    def test_adaptation_tracks_each_precision_axis_and_fallback(self):
        registry = ["wfp32-afp32", "w4-a8", "w4-a4"]
        row = {"layer": 27, "projection": 1, "hardware": 0, "precision": "w4-a8",
               "previous_precision": "-", "switched": 0, "fallback": 0, "fallback_reason": "none",
               "loaded_mask": 7, "calibrated_mask": 7, "eligible_mask": 3, "unloaded_mask": 0,
               "no_policy_mask": 0, "out_of_range_mask": 0, "error_budget_mask": 4}
        rows = [row, {**row, "previous_precision": "w4-a8", "precision": "w4-a4", "switched": 1,
                      "eligible_mask": 5, "error_budget_mask": 2},
                {**row, "previous_precision": "w4-a4", "precision": "wfp32-afp32", "switched": 1,
                 "fallback": 1, "fallback_reason": "hardware_unavailable", "hardware": -1,
                 "calibrated_mask": 0, "eligible_mask": 0, "error_budget_mask": 0}]
        result = multi.adaptation_metrics(rows, registry)
        self.assertEqual(result["transition_counts"], {"precision": 2, "weight": 1, "activation": 2})
        self.assertEqual(result["candidate_rejections"]["error_budget"], 2)
        self.assertEqual(result["candidates_considered_histogram"], {"0": 1, "3": 2})
        self.assertEqual(result["fallback_reasons"], {"hardware_unavailable": 1})
        self.assertEqual(result["by_layer_projection"]["27.gate"]["counts"]["w4-a4"], 1)


class DatasetIntegration(unittest.TestCase):
    def test_quiet_pass_and_instrumented_adaptive_use_same_windows(self):
        registry = [f"w{i}-a8" for i in range(20)] + [multi.REFERENCE]
        case = dict(case="wikitext-0", prefix=256, scored=1, decode_steps=1, condition="idle",
                    steps=[{"decode_us": 100}], nll=2, decode_us=100, prefill_us=50, ttft_us=150,
                    end_to_end_us=170, peak_rss_bytes=4096, resident_variant_bytes=1024,
                    activation_buffer_bytes=512, monitor_us=3, token_fingerprint="987")
        decisions = []
        for layer in range(28):
            for projection in (0, 1):
                decisions.append(dict(case="wikitext-0", layer=layer, projection=projection, token=0,
                    precision=multi.REFERENCE, hardware=0, fallback=1, fallback_reason="reference_only",
                    predicted_error=0, estimated_cost_us=-1, previous_precision="-", switched=0,
                    loaded_mask=(1 << 21) - 1, calibrated_mask=(1 << 21) - 1, eligible_mask=0,
                    unloaded_mask=0, no_policy_mask=0, out_of_range_mask=0, error_budget_mask=0,
                    impossible_mask=(1 << 20) - 1, invalid_cost_mask=0, prepare_us=0, decision_us=.1,
                    dispatch_us=.1, kernel_us=1, projection_wall_us=1.1, feature_us=0,
                    exclusive_dispatch_us=.1, transition_penalty_us=0, resident_variant_bytes=1024))

        def run(_args, _directory, label, _target, _mode, _requests, *, extra):
            if "--quiet-projections" in extra:
                return [case], []
            self.assertEqual(label, "idle-multi-scored-selection")
            return [case], decisions

        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory)
            args = SimpleNamespace(model="qwen3-0.6b", quality_prefix=256, results=results,
                                   profile_settings={"quality_windows": 1, "quality_tokens": 1, "conditions": ["idle"]},
                                   seed=42, manifest={"corpus_sha256": "fixture"}, peak_memory_mib=None, quality_reference="bf16",
                                   min_phase_seconds=0, reference="bf16", fp32="fp32", deployment="q4",
                                   corpus="fixture", splits={"fit": [{"text": "warmup"}]}, configurations=registry,
                                   weight_backend="ggml", variants="variants", variant_id="synthetic", variant_memory_mib=1536)
            with patch.object(multi, "native", side_effect=run) as native:
                values = multi.quality(args, ["stock", *registry, "multi-scored"], ["--detailed-trace", 1])
            self.assertEqual(native.call_count, 26)
            self.assertEqual(len(values), 25)
            self.assertEqual(values["idle", "multi-scored"]["relative_ppl_change_vs_fp32"], 0)
            self.assertEqual(values["idle", "bf16"]["total_nll"], 2)
            adaptation = json.loads((results / "dataset-adaptation.json").read_text())["conditions"]["idle"]
            self.assertEqual(adaptation["projection_executions"], 56)
            self.assertEqual(adaptation["precision"]["counts"][registry[0]], 0)
            self.assertEqual(adaptation["precision"]["counts"][multi.REFERENCE], 56)
            self.assertEqual(adaptation["candidate_rejections"]["impossible"], 56 * 20)
            self.assertEqual(len((results / "dataset-selections.csv").read_text().splitlines()), 57)
            self.assertIn("selection.tsv", adaptation["trace"])
            wrong = [{**case, "token_fingerprint": "654"}]
            with self.assertRaisesRegex(ValueError, "positions differ"):
                multi.check_dataset_windows(args, "different", wrong, multi.token_fingerprint([case]))
            for bad in (float("inf"), -1):
                with self.assertRaisesRegex(ValueError, "negative log-likelihood"):
                    multi.ppl_measurement([{**case, "nll": bad}])

    def test_full_precision_assets_compare_bitwise_widening(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy unavailable for the synthetic tensor fixture")

        class QType(IntEnum):
            F32 = 0
            BF16 = 30

        class FileType(IntEnum):
            ALL_F32 = 0
            MOSTLY_BF16 = 32

        def reader(file_type, tensor_type, values):
            return SimpleNamespace(fields={
                "general.architecture": SimpleNamespace(contents=lambda: "qwen3"),
                "general.file_type": SimpleNamespace(contents=lambda: file_type)},
                tensors=[SimpleNamespace(name="blk.0.attn_q.weight", shape=(2, 1),
                                         tensor_type=tensor_type, data=values)])

        bf = reader(FileType.MOSTLY_BF16, QType.BF16, np.array([0x3f80, 0xc040], dtype=np.uint16))
        fp = reader(FileType.ALL_F32, QType.F32, np.array([1, -3], dtype=np.float32))
        gguf = SimpleNamespace(GGUFReader=lambda path: {"bf": bf, "fp": fp}[path],
                               LlamaFileType=FileType, GGMLQuantizationType=QType)
        result = assets.validate_full_model_tensors("bf", "fp", gguf, np, "qwen3")
        self.assertEqual(result, {"bf16_model": {"BF16": 1}, "fp32_model": {"F32": 1}})
        fp.tensors[0].data[0] = 1.125
        with self.assertRaisesRegex(ValueError, "FP32 values differ"):
            assets.validate_full_model_tensors("bf", "fp", gguf, np, "qwen3")
        fp.tensors[0].tensor_type = QType.BF16
        with self.assertRaisesRegex(ValueError, "tensor format"):
            assets.validate_full_model_tensors("bf", "fp", gguf, np, "qwen3")


if __name__ == "__main__":
    unittest.main()
