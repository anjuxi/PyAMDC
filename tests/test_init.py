"""Transactional init, idempotent reinit, readiness guards and concurrent loading."""

from __future__ import annotations

import os
import threading
import unittest
from unittest.mock import patch

from pyamdc import GpuContext
from pyamdc import runtime as rt

from tests._fake_cl import FakeCL, FakeLibrary, patch_cl


class InitTransactionTests(unittest.TestCase):
    def test_queue_fail_rolls_back_context(self) -> None:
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
            self.assertEqual(gpu.queue(), 0)
            self.assertEqual(gpu.device(), 0)
            self.assertEqual(gpu.context(), 0)
            self.assertEqual(gpu.info().device_name, "")

    def test_double_init_and_explicit_release_counts(self) -> None:
        fake = FakeCL()
        with patch_cl(fake):
            gpu = GpuContext()
            gpu.init(0)
            gpu.init(0)
            self.assertEqual(fake.count_of("clCreateContext"), 2)
            self.assertEqual(fake.count_of("clReleaseContext"), 1)
            self.assertEqual(fake.count_of("clCreateCommandQueue"), 2)
            self.assertEqual(fake.count_of("clReleaseCommandQueue"), 1)
            gpu.release()
            self.assertEqual(fake.count_of("clReleaseContext"), 2)
            self.assertEqual(fake.count_of("clReleaseCommandQueue"), 2)
            self.assertFalse(gpu._ready)
            self.assertEqual(gpu.info().device_name, "")

    def test_release_zero_handles_reinit(self) -> None:
        fake = FakeCL()
        with patch_cl(fake):
            gpu = GpuContext().init(0)
            self.assertNotEqual(gpu.queue(), 0)
            gpu.release()
            self.assertEqual(gpu.queue(), 0)
            self.assertEqual(gpu.device(), 0)
            self.assertEqual(gpu.context(), 0)
            gpu.release()  # idempotent
            self.assertEqual(fake.count_of("clReleaseCommandQueue"), 1)
            self.assertEqual(fake.count_of("clReleaseContext"), 1)
            gpu.init(0)
            self.assertNotEqual(gpu.queue(), 0)
            self.assertTrue(gpu._ready)
            self.assertEqual(gpu.info().device_name, "AMD Fake Device")
            gpu.release()

    def test_bad_device_index_type_rejected(self) -> None:
        with patch_cl(FakeCL()):
            with self.assertRaises(ValueError):
                GpuContext().init(0.5)
            with self.assertRaises(ValueError):
                GpuContext().init(True)

    def test_device_enumeration_error_propagates(self) -> None:
        fake = FakeCL()
        fake.failures["clGetDeviceIDs"] = -5
        with patch_cl(fake):
            with self.assertRaises(rt.GpuError) as caught:
                GpuContext().init(0)
        self.assertEqual(caught.exception.code, -5)

    def test_unready_ops_rejected(self) -> None:
        fake = FakeCL()
        with patch_cl(fake):
            gpu = GpuContext().init(0)
            buf = gpu.alloc_buffer(8)
            program = gpu.build("__kernel void k() {}")
            kernel = gpu.get_kernel(program, "k")
            gpu.release()

            calls = (
                lambda: gpu.build("__kernel void k() {}"),
                lambda: gpu.get_kernel(program, "k"),
                lambda: gpu.alloc_buffer(8),
                lambda: gpu.upload(buf, b"1234"),
                lambda: gpu.download(buf, 4),
                lambda: gpu.copy_buffer(buf, buf, 4),
                lambda: gpu.fill_buffer(buf, 0),
                lambda: gpu.set_arg(kernel, 0, 1),
                lambda: gpu.set_local_arg(kernel, 1, 16),
                lambda: gpu.set_arg_wide(kernel, 0, 1, "int64"),
                lambda: gpu.launch(kernel, 8, 4),
                lambda: gpu.launch_2d(kernel, 8, 8, 4, 4),
                lambda: gpu.launch_3d(kernel, 8, 8, 8, 2, 2, 2),
                lambda: gpu.work_group_limit(kernel),
                lambda: gpu.synchronize(),
                lambda: gpu.time_it(lambda: None),
            )
            for call in calls:
                with self.assertRaises(rt.DeviceUnavailableError):
                    call()
            self.assertEqual(gpu.queue(), 0)
            self.assertEqual(gpu.device(), 0)
            self.assertEqual(gpu.context(), 0)


class ConcurrentLoadTests(unittest.TestCase):
    def test_twenty_threads_bind_once(self) -> None:
        attempts: list[str] = []
        guard = threading.Lock()

        def counting_load(name: str) -> FakeLibrary:
            with guard:
                attempts.append(name)
            return FakeLibrary(name)

        runtime = rt._Runtime()
        with patch.object(rt.ctypes, "WinDLL", counting_load), patch.object(rt.ctypes, "CDLL", counting_load):
            threads = [threading.Thread(target=runtime.load) for _ in range(20)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            runtime.load()  # idempotent
        self.assertTrue(runtime.loaded)
        self.assertEqual(len(attempts), 1)
        self.assertTrue(hasattr(runtime, "clEnqueueFillBuffer"))
        self.assertTrue(hasattr(runtime, "clEnqueueCopyBuffer"))
        self.assertTrue(hasattr(runtime, "clReleaseContext"))

    def test_first_load_fail_then_retry(self) -> None:
        attempts: list[str] = []

        def first_fail(name: str) -> FakeLibrary:
            attempts.append(name)
            if len(attempts) <= 2:  # two default names; first load fails all
                raise OSError("simulate missing library")
            return FakeLibrary(name)

        runtime = rt._Runtime()
        with patch.object(rt.ctypes, "WinDLL", first_fail), patch.object(rt.ctypes, "CDLL", first_fail):
            with self.assertRaises(RuntimeError):
                runtime.load()
            self.assertFalse(runtime.loaded)
            runtime.load()
            runtime.load()
        self.assertTrue(runtime.loaded)
        self.assertEqual(len(attempts), 3)

    def test_load_runtime_idempotent(self) -> None:
        fake = FakeCL()
        with patch_cl(fake):
            rt.load_runtime()
            rt.load_runtime("ignored.dll")
        self.assertTrue(fake.loaded)


@unittest.skipUnless(os.environ.get("PYAMDC_REAL_GPU") == "1", "requires an AMD GPU")
class RealInitTests(unittest.TestCase):
    def test_real_init_and_release(self) -> None:
        rt.load_runtime()
        gpu = GpuContext()
        try:
            gpu.init(0)
            self.assertNotEqual(gpu.queue(), 0)
            self.assertTrue(gpu.info().device_name)
        finally:
            gpu.release()
        self.assertEqual(gpu.queue(), 0)


if __name__ == "__main__":
    unittest.main()
