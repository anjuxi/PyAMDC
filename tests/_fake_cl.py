"""Pure-Python OpenCL stubs, so resource and argument logic can be tested without a GPU.

The injection point is ``pyamdc.runtime.cl``; production code resolves it at call time.
"""

from __future__ import annotations

import contextlib
import ctypes
from typing import Any, Callable
from unittest.mock import patch

from pyamdc import runtime as rt


def _write_code(err, code: int) -> None:
    """Write an error code back into a ``ctypes.byref`` CArgObject; ignore null."""
    if err is None:
        return
    target = getattr(err, "_obj", err)
    try:
        target.value = code
    except AttributeError as exc:
        raise TypeError("error-code target must be a ctypes integer pointer.") from exc


def addr_of(ptr) -> int:
    """Return the memory address of a byref object, ctypes array, or raw pointer."""
    obj = getattr(ptr, "_obj", ptr)
    try:
        return ctypes.addressof(obj)
    except TypeError:
        return ctypes.cast(obj, ctypes.c_void_p).value


class FakeFunc:
    """A callable stub with settable ``restype`` / ``argtypes``, replacing a ctypes function."""

    def __init__(self, callback: Callable[..., Any] | None = None, name: str = ""):
        self.name = name
        self.restype = None
        self.argtypes = None
        self.callback = callback if callback is not None else (lambda *args: rt.CL_SUCCESS)

    def __call__(self, *args):
        return self.callback(*args)


class FakeLibrary:
    """Mimics ctypes.WinDLL/CDLL by generating FakeFunc objects on demand."""

    def __init__(self, name: str = "fake-opencl"):
        self.name = name
        self.funcs: dict[str, FakeFunc] = {}
        self.attr_accesses: list[str] = []

    def __getattr__(self, name: str) -> FakeFunc:
        if name.startswith("__"):
            raise AttributeError(name)
        private = object.__getattribute__(self, "funcs")
        if name not in private:
            private[name] = FakeFunc(name=name)
        object.__getattribute__(self, "attr_accesses").append(name)
        return private[name]


class FakeCL:
    """A full cl stub matching ``_Runtime._bind()``, with call logging and failure injection."""

    def __init__(self, default_arg_count: int = 4, max_work_group: int = 256):
        self.loaded = False
        self.dll = None
        self.calls: list[tuple[str, tuple]] = []
        self.failures: dict[str, int] = {}
        self.fail_counts: dict[str, int] = {}
        self.handle_counter = 1000
        self.default_arg_count = default_arg_count
        self.kernel_arg_counts: dict[int, int] = {}
        self.kernel_info_calls = 0
        self.platform_info: dict[int, bytes | int] = {
            rt.CL_PLATFORM_VENDOR: b"AMD",
            rt.CL_PLATFORM_NAME: b"AMD Fake Platform",
            rt.CL_PLATFORM_VERSION: b"OpenCL 2.1 Fake",
        }
        self.device_info: dict[int, bytes | int] = {
            rt.CL_DEVICE_NAME: b"AMD Fake Device",
            rt.CL_DEVICE_VENDOR: b"Advanced Micro Devices",
            rt.CL_DEVICE_VERSION: b"OpenCL 2.1",
            rt.CL_DEVICE_DRIVER_VERSION: b"3652.0",
            rt.CL_DEVICE_OPENCL_C_VERSION: b"OpenCL C 2.0",
            rt.CL_DEVICE_EXTENSIONS: b"cl_amd_fp64",
            rt.CL_DEVICE_MAX_COMPUTE_UNITS: 8,
            rt.CL_DEVICE_MAX_CLOCK_FREQUENCY: 2000,
            rt.CL_DEVICE_MAX_WORK_GROUP_SIZE: max_work_group,
            rt.CL_DEVICE_GLOBAL_MEM_SIZE: 1 << 30,
            rt.CL_DEVICE_LOCAL_MEM_SIZE: 1 << 16,
            rt.CL_DEVICE_MAX_MEM_ALLOC_SIZE: 1 << 29,
            rt.CL_DEVICE_HOST_UNIFIED_MEMORY: 1,
            rt.CL_DEVICE_DOUBLE_FP_CONFIG: 1 << 4,
        }
        self.build_log = b"fake build ok"
        self.download_data = b"\xa5"
        self.arg_values: list[tuple[int, int, int, bytes | None]] = []
        self.released: list[tuple[str, int]] = []

    # ---- stub helpers ----

    def _new_handle(self) -> int:
        self.handle_counter += 1
        return self.handle_counter

    def _calls(self, name: str, args: tuple) -> None:
        self.calls.append((name, args))

    def _fail_code(self, name: str) -> int | None:
        """One-shot failures take priority, then counted failures; return a code or None."""
        if name in self.failures:
            code = self.failures.pop(name)
            return code
        left = self.fail_counts.get(name, 0)
        if left > 0:
            self.fail_counts[name] = left - 1
            return rt.CL_OUT_OF_RESOURCES
        return None

    def _query(self, param: int, size: int, value, size_ret, table: dict[int, bytes | int]) -> int:
        """Two-stage string query plus scalar write, covering the ``_query_*`` access patterns."""
        data = table.get(param, 0)
        if isinstance(data, bytes):
            payload = data + b"\x00"
            if size == 0 or value is None:
                _write_code(size_ret, len(payload))
                return rt.CL_SUCCESS
            length = min(size, len(payload))
            ctypes.memmove(value, payload, length)
            _write_code(size_ret, length)
            return rt.CL_SUCCESS
        if size == 4:
            raw = ctypes.c_uint32(int(data) & 0xFFFFFFFF)
        else:
            raw = ctypes.c_uint64(int(data) & 0xFFFFFFFFFFFFFFFF)
        if value is not None:
            ctypes.memmove(value, ctypes.byref(raw), min(size, ctypes.sizeof(raw)))
        _write_code(size_ret, ctypes.sizeof(raw))
        return rt.CL_SUCCESS

    def load(self, preferred: str | None = None) -> None:
        """Make ``rt.load_runtime()`` a no-op under stubbing."""
        self.loaded = True

    # ---- platforms and devices ----

    def clGetPlatformIDs(self, count, platforms, count_ret):
        self._calls("clGetPlatformIDs", (count, platforms, count_ret))
        code = self._fail_code("clGetPlatformIDs")
        if code is not None:
            return code
        _write_code(count_ret, 1)
        if platforms is not None:
            platforms[0] = self._new_handle()
        return rt.CL_SUCCESS

    def clGetPlatformInfo(self, handle, param, size, value, size_ret):
        self._calls("clGetPlatformInfo", (handle, param, size, value, size_ret))
        code = self._fail_code("clGetPlatformInfo")
        if code is not None:
            return code
        return self._query(param, size, value, size_ret, self.platform_info)

    def clGetDeviceIDs(self, platform, device_type, count, devices, count_ret):
        self._calls("clGetDeviceIDs", (platform, device_type, count, devices, count_ret))
        code = self._fail_code("clGetDeviceIDs")
        if code is not None:
            return code
        _write_code(count_ret, 1)
        if devices is not None:
            devices[0] = self._new_handle()
        return rt.CL_SUCCESS

    def clGetDeviceInfo(self, handle, param, size, value, size_ret):
        self._calls("clGetDeviceInfo", (handle, param, size, value, size_ret))
        code = self._fail_code("clGetDeviceInfo")
        if code is not None:
            return code
        return self._query(param, size, value, size_ret, self.device_info)

    # ---- context, queue, program, kernel ----

    def clCreateContext(self, props, count, devices, notify, user_data, err):
        self._calls("clCreateContext", (props, count, devices, notify, user_data, err))
        code = self._fail_code("clCreateContext")
        if code is not None:
            _write_code(err, code)
            return 0
        _write_code(err, rt.CL_SUCCESS)
        return self._new_handle()

    def clCreateCommandQueue(self, context, device, properties, err):
        self._calls("clCreateCommandQueue", (context, device, properties, err))
        code = self._fail_code("clCreateCommandQueue")
        if code is not None:
            _write_code(err, code)
            return 0
        _write_code(err, rt.CL_SUCCESS)
        return self._new_handle()

    def clCreateProgramWithSource(self, context, count, strings, lengths, err):
        self._calls("clCreateProgramWithSource", (context, count, strings, lengths, err))
        code = self._fail_code("clCreateProgramWithSource")
        if code is not None:
            _write_code(err, code)
            return 0
        _write_code(err, rt.CL_SUCCESS)
        return self._new_handle()

    def clBuildProgram(self, program, count, devices, options, notify, user_data):
        self._calls("clBuildProgram", (program, count, devices, options, notify, user_data))
        code = self._fail_code("clBuildProgram")
        return code if code is not None else rt.CL_SUCCESS

    def clGetProgramBuildInfo(self, program, device, param, size, value, size_ret):
        self._calls("clGetProgramBuildInfo", (program, device, param, size, value, size_ret))
        code = self._fail_code("clGetProgramBuildInfo")
        if code is not None:
            return code
        return self._query(param, size, value, size_ret,
                          {rt.CL_PROGRAM_BUILD_LOG: self.build_log})

    def clCreateKernel(self, program, name, err):
        self._calls("clCreateKernel", (program, name, err))
        code = self._fail_code("clCreateKernel")
        if code is not None:
            _write_code(err, code)
            return 0
        _write_code(err, rt.CL_SUCCESS)
        handle = self._new_handle()
        self.kernel_arg_counts[handle] = self.default_arg_count
        return handle

    def clGetKernelInfo(self, kernel, param, size, value, size_ret):
        self._calls("clGetKernelInfo", (kernel, param, size, value, size_ret))
        self.kernel_info_calls += 1
        code = self._fail_code("clGetKernelInfo")
        if code is not None:
            return code
        count = self.kernel_arg_counts.get(kernel, self.default_arg_count)
        return self._query(param, size, value, size_ret, {rt.CL_KERNEL_NUM_ARGS: count})

    def clGetKernelWorkGroupInfo(self, kernel, device, param, size, value, size_ret):
        self._calls("clGetKernelWorkGroupInfo", (kernel, device, param, size, value, size_ret))
        code = self._fail_code("clGetKernelWorkGroupInfo")
        if code is not None:
            return code
        return self._query(param, size, value, size_ret,
                          {rt.CL_KERNEL_WORK_GROUP_SIZE: self.device_info.get(
                              rt.CL_DEVICE_MAX_WORK_GROUP_SIZE, 256)})

    def clSetKernelArg(self, kernel, index, size, ptr):
        self._calls("clSetKernelArg", (kernel, index, size, ptr))
        code = self._fail_code("clSetKernelArg")
        if code is not None:
            return code
        if ptr is None:
            value = None
        else:
            value = ctypes.string_at(addr_of(ptr), size)
        self.arg_values.append((kernel, index, size, value))
        return rt.CL_SUCCESS

    # ---- buffers and enqueue ----

    def clCreateBuffer(self, context, flags, size, host_ptr, err):
        self._calls("clCreateBuffer", (context, flags, size, host_ptr, err))
        code = self._fail_code("clCreateBuffer")
        if code is not None:
            _write_code(err, code)
            return 0
        _write_code(err, rt.CL_SUCCESS)
        return self._new_handle()

    def clEnqueueWriteBuffer(self, queue, mem, blocking, offset, cb, ptr, wait_count, waits, event):
        self._calls("clEnqueueWriteBuffer", (queue, mem, blocking, offset, cb, ptr, wait_count, waits, event))
        code = self._fail_code("clEnqueueWriteBuffer")
        return code if code is not None else rt.CL_SUCCESS

    def clEnqueueReadBuffer(self, queue, mem, blocking, offset, cb, ptr, wait_count, waits, event):
        self._calls("clEnqueueReadBuffer", (queue, mem, blocking, offset, cb, ptr, wait_count, waits, event))
        code = self._fail_code("clEnqueueReadBuffer")
        if code is not None:
            return code
        payload = (self.download_data * cb)[:cb]
        if ptr is not None:
            ctypes.memmove(addr_of(ptr), payload, cb)
        return rt.CL_SUCCESS

    def clEnqueueCopyBuffer(self, queue, src, dst, src_offset, dst_offset, cb,
                            wait_count, waits, event):
        self._calls("clEnqueueCopyBuffer", (queue, src, dst, src_offset, dst_offset, cb,
                                         wait_count, waits, event))
        code = self._fail_code("clEnqueueCopyBuffer")
        return code if code is not None else rt.CL_SUCCESS

    def clEnqueueFillBuffer(self, queue, mem, pattern, pattern_size, offset, cb,
                            wait_count, waits, event):
        self._calls("clEnqueueFillBuffer", (queue, mem, pattern, pattern_size, offset, cb,
                                         wait_count, waits, event))
        code = self._fail_code("clEnqueueFillBuffer")
        if code is not None:
            return code
        if pattern is not None:
            self.last_fill_value = int.from_bytes(
                ctypes.string_at(addr_of(pattern), pattern_size), byteorder="little")
        return rt.CL_SUCCESS

    def clEnqueueNDRangeKernel(self, queue, kernel, work_dim, offsets, globals_, locals_,
                               wait_count, waits, event):
        self._calls("clEnqueueNDRangeKernel", (queue, kernel, work_dim, offsets, globals_, locals_,
                                            wait_count, waits, event))
        code = self._fail_code("clEnqueueNDRangeKernel")
        return code if code is not None else rt.CL_SUCCESS

    def clFinish(self, queue):
        self._calls("clFinish", (queue,))
        code = self._fail_code("clFinish")
        return code if code is not None else rt.CL_SUCCESS

    # ---- release ----

    def clReleaseKernel(self, handle):
        self._calls("clReleaseKernel", (handle,))
        code = self._fail_code("clReleaseKernel")
        if code is None:
            self.released.append(("clReleaseKernel", handle))
        return code if code is not None else rt.CL_SUCCESS

    def clReleaseProgram(self, handle):
        self._calls("clReleaseProgram", (handle,))
        code = self._fail_code("clReleaseProgram")
        if code is None:
            self.released.append(("clReleaseProgram", handle))
        return code if code is not None else rt.CL_SUCCESS

    def clReleaseMemObject(self, handle):
        self._calls("clReleaseMemObject", (handle,))
        code = self._fail_code("clReleaseMemObject")
        if code is None:
            self.released.append(("clReleaseMemObject", handle))
        return code if code is not None else rt.CL_SUCCESS

    def clReleaseCommandQueue(self, handle):
        self._calls("clReleaseCommandQueue", (handle,))
        code = self._fail_code("clReleaseCommandQueue")
        if code is None:
            self.released.append(("clReleaseCommandQueue", handle))
        return code if code is not None else rt.CL_SUCCESS

    def clReleaseContext(self, handle):
        self._calls("clReleaseContext", (handle,))
        code = self._fail_code("clReleaseContext")
        if code is None:
            self.released.append(("clReleaseContext", handle))
        return code if code is not None else rt.CL_SUCCESS

    # ---- assertion helpers ----

    def count_of(self, name: str) -> int:
        """Count calls to a given cl method."""
        return sum(1 for called, _ in self.calls if called == name)

    def args_of(self, name: str) -> list[tuple]:
        """Return all recorded argument tuples for a cl method, in order."""
        return [args for called, args in self.calls if called == name]


@contextlib.contextmanager
def patch_cl(fake: FakeCL | None = None):
    """Replace ``pyamdc.runtime.cl`` with a FakeCL for the duration of the context."""
    stub = fake if fake is not None else FakeCL()
    with patch.object(rt, "cl", stub):
        yield stub


# Alias kept for the design docs.
stub_runtime = patch_cl
