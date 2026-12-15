"""Resource lifecycle consistency and exception inheritance."""

from __future__ import annotations

import unittest

from pyamdc import GpuContext, GpuBuffer, GpuKernel, GpuProgram
from pyamdc import runtime as rt

from tests._fake_cl import FakeCL, patch_cl


class ExceptionTests(unittest.TestCase):
    def test_inheritance_and_text(self) -> None:
        self.assertTrue(issubclass(rt.ArgumentError, rt.GpuError))
        self.assertTrue(issubclass(rt.ArgumentError, ValueError))
        self.assertTrue(issubclass(rt.ReleasedError, rt.GpuError))
        self.assertTrue(issubclass(rt.ReleasedError, ValueError))
        self.assertTrue(issubclass(rt.DeviceUnavailableError, rt.GpuError))
        self.assertFalse(issubclass(rt.DeviceUnavailableError, ValueError))

        self.assertEqual(str(rt.GpuError(-1, "test")), "[OpenCL error] test: device not found (code -1)")
        self.assertEqual(str(rt.ArgumentError("bad args")), "bad args")
        self.assertEqual(rt.ArgumentError("bad args").code, rt.CL_SUCCESS)
        self.assertEqual(rt.DeviceUnavailableError(-5, "clCreateCommandQueue").code, -5)
        self.assertEqual(rt.DeviceUnavailableError(-5, "clCreateCommandQueue").what, "clCreateCommandQueue")

    def test_check_default_and_custom_error_type(self) -> None:
        with self.assertRaises(rt.GpuError) as caught:
            rt.check(-30, "invalid args")
        self.assertEqual(caught.exception.code, -30)

        with self.assertRaises(rt.DeviceUnavailableError) as caught:
            rt.check(-5, "clCreateCommandQueue", rt.DeviceUnavailableError)
        self.assertEqual(caught.exception.code, -5)

        rt.check(rt.CL_SUCCESS, "normal return", rt.DeviceUnavailableError)


class LifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self._patcher = patch_cl(FakeCL())
        self.fake: FakeCL = self._patcher.__enter__()
        self.gpu = GpuContext().init(0)

    def tearDown(self) -> None:
        self.gpu.release()
        self._patcher.__exit__(None, None, None)

    def test_buffer_released_access_and_idempotent(self) -> None:
        buf = self.gpu.alloc_buffer(16)
        buf.release()
        self.assertTrue(buf.is_released())
        for call in (
            lambda: buf.handle(),
            lambda: self.gpu.upload(buf, b"abcd"),
            lambda: self.gpu.download(buf, 4),
            lambda: self.gpu.fill_buffer(buf, 0),
            lambda: buf._require_open("test"),
        ):
            with self.assertRaises(ValueError) as caught:
                call()
            self.assertIn("released", str(caught.exception))
            self.assertIsInstance(caught.exception, rt.GpuError)
        buf.release()
        self.assertEqual(self.fake.count_of("clReleaseMemObject"), 1)

    def test_released_program_no_kernel(self) -> None:
        program = self.gpu.build("__kernel void k() {}")
        program.release()
        self.assertTrue(program.is_released())
        with self.assertRaises(ValueError) as caught:
            program.handle()
        self.assertIn("released", str(caught.exception))
        with self.assertRaises(ValueError):
            self.gpu.get_kernel(program, "k")
        self.assertEqual(self.fake.count_of("clCreateKernel"), 0)
        program.release()
        self.assertEqual(self.fake.count_of("clReleaseProgram"), 1)

    def test_kernel_released_entries_raise(self) -> None:
        program = self.gpu.build("__kernel void k() {}")
        kernel = self.gpu.get_kernel(program, "k")
        kernel.release()
        self.assertTrue(kernel.is_released())
        calls = (
            lambda: kernel.handle(),
            lambda: kernel.arg_count(),
            lambda: self.gpu.set_arg(kernel, 0, 1),
            lambda: self.gpu.set_local_arg(kernel, 1, 16),
            lambda: self.gpu.set_arg_wide(kernel, 0, 1, "int64"),
            lambda: self.gpu.launch(kernel, 16, 8),
            lambda: self.gpu.launch_2d(kernel, 16, 16, 8, 8),
            lambda: self.gpu.launch_3d(kernel, 8, 8, 8, 2, 2, 2),
            lambda: self.gpu.work_group_limit(kernel),
        )
        for call in calls:
            with self.assertRaises(ValueError) as caught:
                call()
            self.assertIn("released", str(caught.exception))
        self.assertEqual(self.fake.count_of("clEnqueueNDRangeKernel"), 0)
        self.assertEqual(self.fake.count_of("clSetKernelArg"), 0)
        kernel.release()
        self.assertEqual(self.fake.count_of("clReleaseKernel"), 1)

    def test_context_release_closes_owned_resources(self) -> None:
        buf = self.gpu.alloc_buffer(16)
        program = self.gpu.build("__kernel void k() {}")
        kernel = self.gpu.get_kernel(program, "k")
        self.gpu.release()
        self.assertTrue(all(obj.is_released() for obj in (buf, program, kernel)))
        self.assertEqual(self.fake.count_of("clReleaseMemObject"), 1)
        self.assertEqual(self.fake.count_of("clReleaseProgram"), 1)
        self.assertEqual(self.fake.count_of("clReleaseKernel"), 1)
        self.gpu.release()
        self.assertEqual(self.fake.count_of("clReleaseMemObject"), 1)

    def test_release_error_surfaces_and_keeps_resource_open(self) -> None:
        buf = self.gpu.alloc_buffer(16)
        self.fake.failures["clReleaseMemObject"] = -5
        with self.assertRaises(rt.GpuError):
            buf.release()
        self.assertFalse(buf.is_released())
        buf.release()
        self.assertTrue(buf.is_released())

    def test_destructor_silent(self) -> None:
        buf = GpuBuffer(2001, 0, self.gpu)
        program = GpuProgram(2002, self.gpu)
        kernel = GpuKernel(2003, self.gpu, arg_count=1)
        for obj in (buf, program, kernel):
            obj.__del__()  # must not raise
        context = GpuContext()
        context.__del__()
        self.assertTrue(buf.is_released())
        self.assertTrue(program.is_released())
        self.assertTrue(kernel.is_released())


if __name__ == "__main__":
    unittest.main()
