"""Offset transfers, device-to-device copy and buffer fill."""

from __future__ import annotations

import os
import unittest

from pyamdc import GpuContext, GpuBuffer
from pyamdc import runtime as rt

from tests._fake_cl import FakeCL, patch_cl


class CopyFillTests(unittest.TestCase):
    def setUp(self) -> None:
        self._patcher = patch_cl(FakeCL())
        self.fake: FakeCL = self._patcher.__enter__()
        self.gpu = GpuContext().init(0)

    def tearDown(self) -> None:
        self.gpu.release()
        self._patcher.__exit__(None, None, None)

    def _make_buffer(self, capacity: int = 64) -> GpuBuffer:
        return self.gpu.alloc_buffer(capacity)

    def test_upload_offset_and_size(self) -> None:
        buf = self._make_buffer()
        self.gpu.upload(buf, b"abcdefgh", size=8, offset=4)
        args = self.fake.args_of("clEnqueueWriteBuffer")[0]
        self.assertEqual(args[1], buf.handle())
        self.assertEqual(args[2], rt.CL_TRUE)
        self.assertEqual(args[3], 4)
        self.assertEqual(args[4], 8)

    def test_download_offset_and_default_size(self) -> None:
        buf = self._make_buffer(32)
        data = self.gpu.download(buf, size=8, offset=4)
        self.assertEqual(len(data), 8)
        args = self.fake.args_of("clEnqueueReadBuffer")[-1]
        self.assertEqual(args[3], 4)
        self.assertEqual(args[4], 8)
        self.gpu.download(buf, offset=4)
        self.assertEqual(self.fake.args_of("clEnqueueReadBuffer")[-1][4], 28)

    def test_range_check_and_non_buffer(self) -> None:
        buf = self._make_buffer(16)
        illegal = (
            lambda: self.gpu.upload(buf, b"abcd", size=8, offset=12),
            lambda: self.gpu.download(buf, size=8, offset=12),
            lambda: self.gpu.upload(buf, b"abcd", size=-1),
            lambda: self.gpu.download(buf, offset=-1),
            lambda: self.gpu.upload(buf, b"abcd", size=4, offset=True),
            lambda: self.gpu.download(buf, size=False),
            lambda: self.gpu.upload(buf, None),
            lambda: self.gpu.upload(123, b"abcd"),
        )
        for call in illegal:
            with self.assertRaises((ValueError, TypeError)) as caught:
                call()
            self.assertIsInstance(caught.exception, (ValueError, TypeError))
        # Non-buffer input must raise TypeError without a driver call.
        with self.assertRaises(TypeError):
            self.gpu.upload(buf, None)
        self.assertEqual(self.fake.count_of("clEnqueueWriteBuffer"), 0)

    def test_zero_length_no_driver_call(self) -> None:
        buf = self._make_buffer(16)
        self.assertIsNone(self.gpu.upload(buf, b"abcd", size=0, offset=16))
        self.assertEqual(self.gpu.download(buf, size=0, offset=16), b"")
        self.assertEqual(self.fake.count_of("clEnqueueWriteBuffer"), 0)
        self.assertEqual(self.fake.count_of("clEnqueueReadBuffer"), 0)
        with self.assertRaises(ValueError):
            self.gpu.download(buf, size=0, offset=17)

    def test_copy_five_tuple_order(self) -> None:
        src = self._make_buffer(2048)
        dst = self._make_buffer(2048)
        self.gpu.copy_buffer(src, dst, 1024, src_offset=16, dst_offset=32)
        args = self.fake.args_of("clEnqueueCopyBuffer")[0]
        self.assertEqual(args[0], self.gpu.queue())
        self.assertEqual(args[1], src.handle())
        self.assertEqual(args[2], dst.handle())
        self.assertEqual((args[3], args[4], args[5]), (16, 32, 1024))
        self.assertEqual(self.fake.count_of("clFinish"), 1)
        self.assertEqual(self.fake.count_of("clEnqueueReadBuffer"), 0)
        self.assertEqual(self.fake.count_of("clEnqueueWriteBuffer"), 0)

    def test_copy_released_and_out_of_range(self) -> None:
        src = self._make_buffer(64)
        dst = self._make_buffer(64)
        src.release()
        with self.assertRaises(ValueError) as caught:
            self.gpu.copy_buffer(src, dst, 4)
        self.assertIn("released", str(caught.exception))
        with self.assertRaises(ValueError):
            self.gpu.copy_buffer(dst, dst, 65)
        with self.assertRaises(ValueError):
            self.gpu.copy_buffer(dst, dst, 4, dst_offset=61)
        self.assertEqual(self.fake.count_of("clEnqueueCopyBuffer"), 0)

    def test_fill_pattern_and_range(self) -> None:
        buf = self._make_buffer(32)
        self.gpu.fill_buffer(buf, 0x12345678, nbytes=8, offset=4)
        args = self.fake.args_of("clEnqueueFillBuffer")[0]
        self.assertEqual(args[0], self.gpu.queue())
        self.assertEqual(args[1], buf.handle())
        self.assertEqual(args[3], 4)
        self.assertEqual((args[4], args[5]), (4, 8))
        self.assertEqual(self.fake.last_fill_value, 0x12345678)

        for pattern in (-1, 0x100000000, True, 1.5):
            with self.assertRaises(ValueError):
                self.gpu.fill_buffer(buf, pattern, nbytes=4)
        with self.assertRaises(ValueError):
            self.gpu.fill_buffer(buf, 0, nbytes=32, offset=1)
        self.assertEqual(self.fake.count_of("clEnqueueFillBuffer"), 1)

    def test_fill_default_size_and_zero(self) -> None:
        buf = self._make_buffer(16)
        self.gpu.fill_buffer(buf, 0xFF, offset=8)
        self.assertEqual(self.fake.args_of("clEnqueueFillBuffer")[-1][5], 8)
        self.gpu.fill_buffer(buf, 0xFF, nbytes=0, offset=16)
        self.assertEqual(self.fake.count_of("clEnqueueFillBuffer"), 1)


@unittest.skipUnless(os.environ.get("PYAMDC_REAL_GPU") == "1", "requires an AMD GPU")
class RealCopyTests(unittest.TestCase):
    def test_real_device_copy(self) -> None:
        from pyamdc import BASIC_KERNELS

        rt.load_runtime()
        with GpuContext().init(0) as gpu:
            program = gpu.build(BASIC_KERNELS)
            src = gpu.alloc_buffer(16)
            dst = gpu.alloc_buffer(16)
            try:
                gpu.upload(src, b"\x01" * 16)
                gpu.copy_buffer(src, dst, 16)
                self.assertEqual(gpu.download(dst), b"\x01" * 16)
            finally:
                src.release()
                dst.release()
                program.release()


if __name__ == "__main__":
    unittest.main()
