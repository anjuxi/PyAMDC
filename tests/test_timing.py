"""Synchronous timing helper: patched perf_counter, error propagation, clFinish."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from pyamdc import GpuContext
from pyamdc import runtime as rt

from tests._fake_cl import FakeCL, patch_cl


class TimingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._patcher = patch_cl(FakeCL())
        self.fake: FakeCL = self._patcher.__enter__()
        self.gpu = GpuContext().init(0)

    def tearDown(self) -> None:
        self.gpu.release()
        self._patcher.__exit__(None, None, None)

    def test_deterministic_timing_and_args(self) -> None:
        seen = {}

        def task(a, b=0):
            seen["args"] = (a, b)
            return a + b

        with patch("pyamdc.gpu.time.perf_counter", side_effect=[1.0, 1.05]):
            ms = self.gpu.time_it(task, 2, b=3)
        self.assertAlmostEqual(ms, 50.0)
        self.assertEqual(seen["args"], (2, 3))
        self.assertEqual(self.fake.count_of("clFinish"), 1)
        self.assertEqual(self.fake.args_of("clFinish")[0][0], self.gpu.queue())

    def test_exception_not_swallowed_still_syncs(self) -> None:
        def task():
            raise ValueError("task failed")

        with self.assertRaisesRegex(ValueError, "task failed"):
            self.gpu.time_it(task)
        self.assertEqual(self.fake.count_of("clFinish"), 1)

    def test_clfinish_failure_raises_gpuerror(self) -> None:
        self.fake.failures["clFinish"] = -5
        with self.assertRaises(rt.GpuError):
            self.gpu.time_it(lambda: None)

    def test_positive_result_no_queue_change(self) -> None:
        props = self.fake.args_of("clCreateCommandQueue")[0][2]
        ms = self.gpu.time_it(lambda: None)
        self.assertIsInstance(ms, float)
        self.assertGreaterEqual(ms, 0.0)
        self.assertEqual(props, 0)
        self.assertEqual(self.fake.args_of("clCreateCommandQueue")[0][2], 0)
        with self.assertRaises(rt.DeviceUnavailableError):
            self.gpu.release()
            self.gpu.time_it(lambda: None)


if __name__ == "__main__":
    unittest.main()
