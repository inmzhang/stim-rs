import sys
import unittest

from tools.benchmark import check_baseline, sample, summarize


class BenchmarkTests(unittest.TestCase):
    def test_early_exit_names_the_case(self):
        with self.assertRaisesRegex(SystemExit, "Benchmark -c exited early"):
            sample(sys.executable, "-c", "raise SystemExit(2)")

    def test_report_uses_per_iteration_time_and_whole_process_peak(self):
        samples = [
            {"elapsed_ns": t, "iterations": n, "peak_kib": kib}
            for t, n, kib in [(4, 2, 40), (9, 3, 20), (900, 1, 30)]
        ]
        result = summarize(samples)
        self.assertEqual(result["median_ns"], 3)
        self.assertEqual(result["mad_ns"], 1)
        self.assertEqual(result["relative_mad"], 1 / 3)
        self.assertEqual(result["peak_kib"], 40)
        self.assertEqual(result["samples"], samples)

    def test_reject_incomparable_trials(self):
        env = {"cpu": "a", "harness_sha256": "abc", "stim_commit": "f" * 40}
        cases = {"test": {"samples": [1, 2, 3]}}
        old = {"cases": cases, "environment": env, "trial_ms": 30}
        check_baseline(old, dict(env, crate_version="0.5.0"), 30, 3, cases)
        for new_env, ms, trials, workloads in [
            (dict(env, cpu="b"), 30, 3, cases),
            (dict(env, harness_sha256="def"), 30, 3, cases),
            (env, 200, 3, cases),
            (env, 30, 9, cases),
            (env, 30, 3, {"different": None}),
        ]:
            with self.assertRaises(ValueError):
                check_baseline(old, new_env, ms, trials, workloads)
