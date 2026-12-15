"""Independent QA checks of the high-risk acceptance criteria.

Every case injects a FakeCL via ``patch.object(rt, "cl", FakeCL)``.
Case ids Q01-Q17 map to docs/qa-report.md.
"""

from __future__ import annotations

import ctypes
import struct
import unittest
from unittest.mock import patch

from pyamdc import GpuContext, GpuBuffer, GpuKernel, GpuProgram
from pyamdc import runtime as rt

from tests._fake_cl import FakeCL, patch_cl


class _InitStubCase(unittest.TestCase):
    """Fixture providing a FakeCL and an initialized GpuContext."""

    def setUp(self) -> None:
        self._patcher = patch_cl(FakeCL())
        self.fake: FakeCL = self._patcher.__enter__()
        self.gpu = GpuContext().init(0)

    def tearDown(self) -> None:
        self.gpu.release()
        self._patcher.__exit__(None, None, None)


class QAVerifyCopyOffset(_InitStubCase):
    def test_q01_copy_size_t_order_no_host_roundtrip(self) -> None:
        """clEnqueueCopyBuffer uses (src_off, dst_off, cb) and does no host read/write."""
        src = self.gpu.alloc_buffer(512)
        dst = self.gpu.alloc_buffer(1024)
        self.gpu.copy_buffer(src, dst, 128, src_offset=7, dst_offset=300)

        records = self.fake.args_of("clEnqueueCopyBuffer")
        self.assertEqual(len(records), 1)
        (queue, s, d, src_off, dst_off, cb, wait_count, waits, event) = records[0]
        self.assertEqual(queue, self.gpu.queue())
        self.assertEqual(s, src.handle())
        self.assertEqual(d, dst.handle())
        self.assertEqual((src_off, dst_off, cb), (7, 300, 128))
        self.assertEqual((wait_count, waits, event), (0, None, None))
        self.assertEqual(self.fake.count_of("clEnqueueReadBuffer"), 0)
        self.assertEqual(self.fake.count_of("clEnqueueWriteBuffer"), 0)
        self.assertEqual(self.fake.count_of("clFinish"), 1)

    def test_q13_offset_transfer_and_bad_input(self) -> None:
        """Offsets are passed through; non-buffer inputs raise TypeError."""
        buf = self.gpu.alloc_buffer(64)
        self.gpu.upload(buf, b"ABCDEFGH", size=8, offset=5)
        write = self.fake.args_of("clEnqueueWriteBuffer")[-1]
        self.assertEqual((write[3], write[4]), (5, 8))
        self.assertEqual(write[2], rt.CL_TRUE)

        data = self.gpu.download(buf, size=8, offset=5)
        read = self.fake.args_of("clEnqueueReadBuffer")[-1]
        self.assertEqual((read[3], read[4]), (5, 8))
        self.assertEqual(len(data), 8)

        before = self.fake.count_of("clEnqueueWriteBuffer")
        for bad in (None, 123, "abc"):
            with self.assertRaises(TypeError):
                self.gpu.upload(buf, bad)
        with self.assertRaises(TypeError):
            self.gpu.upload(123, b"abcd")  # not a GpuBuffer
        self.assertEqual(self.fake.count_of("clEnqueueWriteBuffer"), before)

    def test_q14_runtime_injection_point(self) -> None:
        """Runtime replacement of rt.cl must change behavior immediately."""

        class SentinelCL(FakeCL):
            def clFinish(self, queue):  # type: ignore[override]
                self.intercepted = True
                return super().clFinish(queue)

        with patch_cl(SentinelCL()) as spy:
            gpu = GpuContext().init(0)
            gpu.synchronize()
            self.assertTrue(getattr(spy, "intercepted", False))
            gpu.release()


class QAVerifyInitRollback(unittest.TestCase):
    def test_q02_queue_fail_rolls_back_context(self) -> None:
        """On queue failure, context is released once, queue zero times, state reset."""
        fake = FakeCL()
        fake.failures["clCreateCommandQueue"] = -5
        with patch_cl(fake):
            gpu = GpuContext()
            with self.assertRaises(rt.DeviceUnavailableError) as caught:
                gpu.init(0)
            self.assertEqual(caught.exception.code, -5)
            self.assertEqual(fake.count_of("clReleaseContext"), 1)
            self.assertEqual(fake.count_of("clReleaseCommandQueue"), 0)
            self.assertFalse(gpu._ready)
            self.assertEqual((gpu.queue(), gpu.device(), gpu.context()), (0, 0, 0))
            info = gpu.info()
            self.assertEqual((info.platform_name, info.device_name, info.max_work_group), ("", "", 0))
            self.assertFalse(info.fp64)

    def test_q03_info_failure_also_rolls_back(self) -> None:
        """On _collect_info failure, queue and context are released in reverse order."""
        fake = FakeCL()
        fake.failures["clGetDeviceInfo"] = -30  # first triggered inside _collect_info
        with patch_cl(fake):
            gpu = GpuContext()
            with self.assertRaises(rt.GpuError):
                gpu.init(0)
            self.assertEqual(fake.count_of("clReleaseCommandQueue"), 1)
            self.assertEqual(fake.count_of("clReleaseContext"), 1)
            self.assertFalse(gpu._ready)
            self.assertEqual(gpu.info().device_name, "")
            self.assertEqual((gpu.queue(), gpu.context()), (0, 0))


class QAVerifyExceptions(unittest.TestCase):
    def test_q04_dual_inheritance_catch(self) -> None:
        """ArgumentError and ReleasedError are both GpuError and ValueError."""
        for cls in (rt.ArgumentError, rt.ReleasedError):
            caught_by = set()
            try:
                raise cls("dual catch")
            except rt.GpuError:
                caught_by.add("GpuError")
            try:
                raise cls("dual catch")
            except ValueError:
                caught_by.add("ValueError")
            self.assertEqual(caught_by, {"GpuError", "ValueError"}, cls.__name__)
            self.assertIsInstance(cls("text"), rt.GpuError)
            self.assertIsInstance(cls("text"), ValueError)
            self.assertEqual(str(cls("clean text")), "clean text")

    def test_q05_build_error_text_unchanged(self) -> None:
        """BuildError and GpuError(code, what) keep their message format."""
        err = rt.GpuError(-1, "x")
        self.assertEqual(str(err), "[OpenCL error] x: device not found (code -1)")
        self.assertEqual((err.code, err.what), (-1, "x"))

        with patch_cl(FakeCL()) as fake:
            gpu = GpuContext().init(0)
            fake.failures["clBuildProgram"] = -11
            with self.assertRaises(rt.BuildError) as caught:
                gpu.build("bad")
            ce = caught.exception
            self.assertIsInstance(ce, rt.GpuError)
            self.assertNotIsInstance(ce, ValueError)
            self.assertEqual(ce.code, -11)
            self.assertEqual(ce.log, "fake build ok")
            self.assertIn("fake build ok", str(ce))
            self.assertEqual(fake.count_of("clReleaseProgram"), 1)
            gpu.release()


class QAVerifyFill(_InitStubCase):
    def test_q06_fill_pattern_bounds(self) -> None:
        """Fill accepts 0 and 0xFFFFFFFF, rejects negatives and overflow; zero size is a no-op."""
        buf = self.gpu.alloc_buffer(16)
        self.gpu.fill_buffer(buf, 0, nbytes=4, offset=0)
        self.gpu.fill_buffer(buf, 0xFFFFFFFF, nbytes=4, offset=4)
        self.assertEqual(self.fake.count_of("clEnqueueFillBuffer"), 2)
        self.assertEqual(self.fake.last_fill_value, 0xFFFFFFFF)

        self.gpu.fill_buffer(buf, 1, nbytes=0, offset=16)  # trailing no-op is valid
        self.assertEqual(self.fake.count_of("clEnqueueFillBuffer"), 2)
        with self.assertRaises(ValueError):
            self.gpu.fill_buffer(buf, 1, nbytes=0, offset=17)

        for mode in (-1, 0x100000000):
            with self.assertRaises(ValueError) as caught:
                self.gpu.fill_buffer(buf, mode, nbytes=4)
            self.assertIsInstance(caught.exception, rt.GpuError)
        self.assertEqual(self.fake.count_of("clEnqueueFillBuffer"), 2)


class QAVerifyArgsLaunch(_InitStubCase):
    def test_q07_arg_count_queried_once(self) -> None:
        """clGetKernelInfo runs once per kernel; repeated set_arg never queries again."""
        program = self.gpu.build("__kernel void k() {}")
        kernel = self.gpu.get_kernel(program, "k")
        self.assertEqual(self.fake.kernel_info_calls, 1)
        self.assertEqual(kernel.arg_count(), 4)
        for i in range(10):
            self.gpu.set_arg(kernel, i % 4, 1)
        self.gpu.set_local_arg(kernel, 0, 16)
        self.gpu.set_arg_wide(kernel, 1, 2.0, "double")
        self.assertEqual(self.fake.kernel_info_calls, 1)
        self.assertEqual(self.fake.count_of("clGetKernelInfo"), 1)
        self.gpu.get_kernel(program, "k")
        self.assertEqual(self.fake.kernel_info_calls, 2)

    def test_q08_wide_arg_bounds_and_types(self) -> None:
        """int64 lower bound, uint64 high bit, double 8 bytes; bool rejected, overflow raised."""
        kernel = self.gpu.get_kernel(self.gpu.build("__kernel void k() {}"), "k")
        cases = (
            ("int64", -(1 << 63), lambda r: int.from_bytes(r, "little", signed=True)),
            ("uint64", 0xFFFFFFFFFFFFFFFF, lambda r: int.from_bytes(r, "little")),
            ("double", 2.718281828459045, lambda r: struct.unpack("<d", r)[0]),
        )
        for index, (kind, value, decode) in enumerate(cases):
            self.gpu.set_arg_wide(kernel, index, value, kind)
            _kh, arg_index, size, raw = self.fake.arg_values[-1]
            self.assertEqual((arg_index, size), (index, 8))
            self.assertEqual(decode(raw), value)

        before = self.fake.count_of("clSetKernelArg")
        for kind in ("int64", "uint64", "double"):
            for flag in (True, False):
                with self.assertRaises(TypeError):
                    self.gpu.set_arg_wide(kernel, 0, flag, kind)
        for kind, value in (
            ("int64", 1 << 63), ("int64", -(1 << 63) - 1),
            ("uint64", 1 << 64), ("uint64", -1),
        ):
            with self.assertRaises(OverflowError):
                self.gpu.set_arg_wide(kernel, 0, value, kind)
        self.assertEqual(self.fake.count_of("clSetKernelArg"), before)

    def test_q11_3d_zero_limit_skips_check(self) -> None:
        """A max_work_group of 0 means unlimited; large groups are accepted."""
        with patch_cl(FakeCL(max_work_group=0)) as fake:
            gpu = GpuContext().init(0)
            kernel = gpu.get_kernel(gpu.build("__kernel void k() {}"), "k")
            self.assertEqual(gpu.info().max_work_group, 0)
            gpu.launch_3d(kernel, 64, 64, 64, 32, 32, 32)
            args = fake.args_of("clEnqueueNDRangeKernel")[-1]
            self.assertEqual(args[2], 3)
            self.assertEqual(list(args[4]), [64, 64, 64])
            self.assertEqual(list(args[5]), [32, 32, 32])
            self.assertEqual(fake.count_of("clEnqueueNDRangeKernel"), 1)
            gpu.release()

    def test_q12_3d_bounds_rejected(self) -> None:
        """Oversized group product or non-divisible dimension raises without a driver call."""
        kernel = self.gpu.get_kernel(self.gpu.build("__kernel void k() {}"), "k")
        illegal = (
            (8, 8, 8, 16, 16, 4),  # 1024 > 256
            (7, 8, 8, 2, 2, 2),
            (8, 7, 8, 2, 2, 2),
            (8, 8, 7, 2, 2, 2),
            (8, 8, 8, 2, 3, 2),
            (8, 8, 8, 2, 2, 3),
            (8, 8, 8, 2, 2, True),
        )
        for dims in illegal:
            with self.assertRaises(ValueError):
                self.gpu.launch_3d(kernel, *dims)
        self.assertEqual(self.fake.count_of("clEnqueueNDRangeKernel"), 0)


class QAVerifyLifecycle(_InitStubCase):
    def test_q09_released_access_and_idempotent(self) -> None:
        """Handle guards, no kernel created from a released program, release exactly once."""
        program = self.gpu.build("__kernel void k() {}")
        kernel = self.gpu.get_kernel(program, "k")
        base_create = self.fake.count_of("clCreateKernel")

        program.release()
        self.assertTrue(program.is_released())
        for call in (program.handle, lambda: self.gpu.get_kernel(program, "k")):
            with self.assertRaises(ValueError) as caught:
                call()
            self.assertIsInstance(caught.exception, rt.GpuError)
            self.assertIn("released", str(caught.exception))
        self.assertEqual(self.fake.count_of("clCreateKernel"), base_create)
        program.release()
        self.assertEqual(self.fake.count_of("clReleaseProgram"), 1)

        kernel.release()
        self.assertTrue(kernel.is_released())
        for call in (kernel.handle, kernel.arg_count):
            with self.assertRaises(ValueError) as caught:
                call()
            self.assertIsInstance(caught.exception, rt.GpuError)
        kernel.release()
        self.assertEqual(self.fake.count_of("clReleaseKernel"), 1)


class QAVerifyTiming(_InitStubCase):
    def test_q15_time_it_timing_and_args(self) -> None:
        """Two perf_counter samples give the expected milliseconds; clFinish called once."""
        seen = []

        def task(a, b=0):
            seen.append((a, b))
            return a + b

        with patch("pyamdc.gpu.time.perf_counter", side_effect=[10.0, 10.025]):
            ms = self.gpu.time_it(task, 3, b=4)
        self.assertAlmostEqual(ms, 25.0, places=6)
        self.assertEqual(seen, [(3, 4)])
        self.assertEqual(self.fake.count_of("clFinish"), 1)
        self.assertEqual(self.fake.args_of("clFinish")[0][0], self.gpu.queue())

    def test_q16_task_error_propagates_still_syncs(self) -> None:
        """Task error propagates while clFinish still runs once."""

        def task():
            raise RuntimeError("task original error")

        with self.assertRaisesRegex(RuntimeError, "task original error"):
            self.gpu.time_it(task)
        self.assertEqual(self.fake.count_of("clFinish"), 1)

    def test_q17_original_error_wins_on_double_failure(self) -> None:
        """Original task error wins; clFinish failure is kept in the exception chain.

        The caller sees the original ValueError("task original error"); the sync error
        is in __cause__ (or __context__), and clFinish is still called once.
        """
        self.fake.failures["clFinish"] = -5

        def task():
            raise ValueError("task original error")

        with self.assertRaises(ValueError) as caught:
            self.gpu.time_it(task)
        exc = caught.exception
        self.assertIn("task original error", str(exc))
        # The clFinish GpuError must be chained via __cause__ or __context__.
        chain = exc.__cause__ if exc.__cause__ is not None else exc.__context__
        self.assertIsInstance(chain, rt.GpuError)
        self.assertIn("clFinish", chain.what)
        self.assertEqual(chain.code, -5)
        # clFinish is called exactly once.
        self.assertEqual(self.fake.count_of("clFinish"), 1)


if __name__ == "__main__":
    unittest.main()
