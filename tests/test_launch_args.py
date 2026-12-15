"""3D launch, wide argument encoding and argument-count caching."""

from __future__ import annotations

import ctypes
import struct
import unittest

from pyamdc import GpuContext
from pyamdc import runtime as rt

from tests._fake_cl import FakeCL, patch_cl


class LaunchArgTests(unittest.TestCase):
    def setUp(self) -> None:
        self._patcher = patch_cl(FakeCL(default_arg_count=4))
        self.fake: FakeCL = self._patcher.__enter__()
        self.gpu = GpuContext().init(0)
        self.program = self.gpu.build("__kernel void k() {}")
        self.kernel = self.gpu.get_kernel(self.program, "k")

    def tearDown(self) -> None:
        self.gpu.release()
        self._patcher.__exit__(None, None, None)

    def test_arg_count_queried_once(self) -> None:
        self.assertEqual(self.kernel.arg_count(), 4)
        self.assertEqual(self.fake.kernel_info_calls, 1)
        for _ in range(10):
            self.gpu.set_arg(self.kernel, 0, 7)
        self.gpu.set_local_arg(self.kernel, 1, 128)
        self.gpu.set_arg_wide(self.kernel, 2, 9, "int64")
        self.assertEqual(self.kernel.arg_count(), 4)
        self.assertEqual(self.fake.kernel_info_calls, 1)
        second = self.gpu.get_kernel(self.program, "k")
        self.assertEqual(second.arg_count(), 4)
        self.assertEqual(self.fake.kernel_info_calls, 2)

    def test_wide_arg_encoding(self) -> None:
        cases = (
            ("int64", -(1 << 62) + 3, lambda raw: int.from_bytes(raw, "little", signed=True)),
            ("uint64", (1 << 63) + 7, lambda raw: int.from_bytes(raw, "little")),
            ("double", 3.5, lambda raw: struct.unpack("<d", raw)[0]),
        )
        for index, (kind, value, decode) in enumerate(cases):
            self.gpu.set_arg_wide(self.kernel, index, value, kind)
            kernel_handle, arg_index, size, raw = self.fake.arg_values[-1]
            self.assertEqual(kernel_handle, self.kernel.handle())
            self.assertEqual(arg_index, index)
            self.assertEqual(size, 8)
            self.assertEqual(decode(raw), value)

        self.assertIsInstance(
            self.fake.args_of("clSetKernelArg")[-1][3]._obj, ctypes.c_double)

    def test_wide_arg_bounds_and_kind(self) -> None:
        illegal = (
            lambda: self.gpu.set_arg_wide(self.kernel, 0, 1 << 63, "int64"),
            lambda: self.gpu.set_arg_wide(self.kernel, 0, -(1 << 63) - 1, "int64"),
            lambda: self.gpu.set_arg_wide(self.kernel, 0, -1, "uint64"),
            lambda: self.gpu.set_arg_wide(self.kernel, 0, 1 << 64, "uint64"),
        )
        for call in illegal:
            with self.assertRaises(OverflowError):
                call()
        with self.assertRaises(TypeError):
            self.gpu.set_arg_wide(self.kernel, 0, True, "int64")
        with self.assertRaises(TypeError):
            self.gpu.set_arg_wide(self.kernel, 0, True, "double")
        with self.assertRaises(ValueError):
            self.gpu.set_arg_wide(self.kernel, 0, 1, "float32")
        with self.assertRaises(IndexError):
            self.gpu.set_arg_wide(self.kernel, 4, 1, "int64")
        self.assertEqual(self.fake.count_of("clSetKernelArg"), 0)

    def test_3d_launch_args(self) -> None:
        self.gpu.launch_3d(self.kernel, 64, 32, 16, 8, 4, 2)
        args = self.fake.args_of("clEnqueueNDRangeKernel")[-1]
        self.assertEqual(args[2], 3)
        self.assertEqual(list(args[3]), [0, 0, 0])
        self.assertEqual(list(args[4]), [64, 32, 16])
        self.assertEqual(list(args[5]), [8, 4, 2])
        self.assertEqual(self.fake.count_of("clEnqueueNDRangeKernel"), 1)

    def test_3d_invalid_dims_no_driver(self) -> None:
        illegal = (
            (0, 8, 8, 2, 2, 2),
            (8, -8, 8, 2, 2, 2),
            (7, 8, 8, 2, 2, 2),
            (8, 8, 8, 16, 16, 4),  # work group 1024 > device limit 256
            (8, 8, 8, 2, 2, True),
        )
        for dims in illegal:
            with self.assertRaises(ValueError):
                self.gpu.launch_3d(self.kernel, *dims)
        self.assertEqual(self.fake.count_of("clEnqueueNDRangeKernel"), 0)

    def test_non_integer_launch_dims_rejected(self) -> None:
        illegal = (
            lambda: self.gpu.launch(self.kernel, 8.5, 4),
            lambda: self.gpu.launch(self.kernel, 8, True),
            lambda: self.gpu.launch_2d(self.kernel, 8.5, 8, 4, 4),
            lambda: self.gpu.launch_2d(self.kernel, 8, 8, 4, False),
            lambda: self.gpu.launch_3d(self.kernel, 8, 8, 8, 2, 2, 2.5),
        )
        for call in illegal:
            with self.assertRaises(ValueError):
                call()
        self.assertEqual(self.fake.count_of("clEnqueueNDRangeKernel"), 0)

    def test_1d_2d_and_workgroup_limit(self) -> None:
        self.gpu.launch(self.kernel, 100, 8)
        args = self.fake.args_of("clEnqueueNDRangeKernel")[-1]
        self.assertEqual(args[2], 1)
        self.assertEqual(list(args[4]), [104])
        self.gpu.launch_2d(self.kernel, 16, 16, 8, 8)
        args = self.fake.args_of("clEnqueueNDRangeKernel")[-1]
        self.assertEqual(args[2], 2)
        self.assertEqual(list(args[4]), [16, 16])
        self.assertEqual(self.gpu.work_group_limit(self.kernel), 256)


if __name__ == "__main__":
    unittest.main()
