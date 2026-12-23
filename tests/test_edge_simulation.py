import pathlib
import sys
import unittest
from tempfile import TemporaryDirectory
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
from edge_simulation import (REFERENCE, DEPLOYMENT, LAYOUTS, MIB, Phase, Observation,
                             admissible, decision, execute, experiment, resident_subsets,
                             sidecar_bytes, trajectory, load)
from compile_policy import Row

def cell(cost=1., low=.0, high=.1, error=0., inspection=.0, slope=0.):
    return Row(16, (low, high, 0., 0., 0., 0., slope, error, 0., cost,
                    inspection, 0., 0.0))

def region_data():
    # W4 faster at idle than W6; W6 wins under the fitted h=1 costs.
    base = {REFERENCE: cell(10), DEPLOYMENT: cell(3, error=.03),
            "w6-a8": cell(4, error=.02), "w3-a8": cell(1, error=.2)}
    stressed = {REFERENCE: cell(12), DEPLOYMENT: cell(20, error=.03),
                "w6-a8": cell(6, error=.02), "w3-a8": cell(1, error=.2)}
    return {0: base.copy(), 2: base.copy(), 1: stressed.copy(), 3: stressed.copy()}

class SimulationTests(unittest.TestCase):
    def test_layout_exact_bytes_and_fail_closed(self):
        self.assertEqual(sidecar_bytes((REFERENCE, DEPLOYMENT), 28, 1024, 3072), 672 * MIB)
        self.assertEqual(sidecar_bytes((REFERENCE, DEPLOYMENT, 'w6-a8'), 28, 1024, 3072),
                         849149952)
        with self.assertRaises(ValueError):
            list(resident_subsets(region_data(), .1, 0, 1, 256, 256))
        plans = list(resident_subsets(region_data(), .1, 10 * MIB, 1, 256, 256))
        self.assertFalse(any("w3-a8" in p for p in plans))

    def test_guard_domain_and_budget(self):
        row = cell(error=.02, slope=1.)
        self.assertTrue(admissible(row, .05, .1))
        self.assertFalse(admissible(row, .09, .1))
        self.assertFalse(admissible(row, float("nan"), .1))
        self.assertFalse(admissible(row, .2, .1))

    def test_dynamic_selection_and_safe_fallback(self):
        r = region_data()
        resident = (REFERENCE, DEPLOYMENT, "w6-a8")
        idle = Observation(0, 0, .05, Phase("idle", 0, 1, 1))
        busy = Observation(1, 0, .05, Phase("busy", 1, 1, 1))
        ood = Observation(2, 0, 1., Phase("ood", 0, 1, 1))
        unknown = Observation(3, 0, .05, Phase("unknown", -1, 1, 1))
        def choose(obs):
            return decision(r, obs, 0, resident, "adaptive", None, .1, 1, 0., True, 0.)
        self.assertEqual(choose(idle)[0], DEPLOYMENT)
        self.assertEqual(choose(busy)[0], "w6-a8")
        self.assertEqual(choose(ood), (REFERENCE, 0., 10., True))
        self.assertEqual(choose(unknown), (REFERENCE, 0., 10., True))
        self.assertEqual(decision(r, busy, 0, resident, "adaptive", DEPLOYMENT, .1, 1, 0, True, 10)[0],
                         DEPLOYMENT)

    def test_identical_trace_and_tuning_seed_are_reproducible(self):
        regions = region_data()
        phases = (Phase("idle", 0, 1, 1), Phase("busy", 1, 1, 1), Phase("back", 0, 1, 1), Phase("unknown", -1, 1, 1))
        args = [regions, [0], phases, 32, 16, 77, .05, 10*MIB, 256, 256, .1, 1, 0, True, 0]
        first = experiment(*args)
        second = experiment(*args)
        self.assertEqual(first, second)
        self.assertEqual(first["adaptive"]["predicted_bound_violations"], 0)
        self.assertEqual(first["adaptive"]["phase_selections"]["unknown"], {REFERENCE: 16})
        self.assertEqual(first["adaptive"]["projections"], 64)
        self.assertGreaterEqual(first["adaptive"]["forced_fallback_fraction"], .25)
        self.assertGreater(first["modeled_projection_cost_ratio_static_over_adaptive"], 1)
        self.assertLessEqual(first["adaptive"]["sidecar_bytes"], 10*MIB)

    def test_single_native_candidate_control(self):
        regions = region_data()
        samples = list(trajectory(regions, [0], (Phase("idle", 0, 1, 1),), 8, 123, 0))
        a = execute(regions, samples, (REFERENCE, DEPLOYMENT), "adaptive", .1, 1, 0, True, 0)
        b = execute(regions, samples, (REFERENCE, DEPLOYMENT), DEPLOYMENT, .1, 1, 0, True, 0)
        self.assertEqual(a["total_cost_coordinate"], b["total_cost_coordinate"])
        self.assertEqual(a["selections"], b["selections"])

if __name__ == '__main__':
    unittest.main()
