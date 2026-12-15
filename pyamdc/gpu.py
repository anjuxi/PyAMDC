"""Device context, buffers, programs and kernels built on the OpenCL binding.

Everything goes through ``rt.cl.<fn>`` at call time, so tests can swap the whole
function table with ``patch.object(rt, "cl", FakeCL)`` and run without a GPU.
"""

from __future__ import annotations

import ctypes
import time
import weakref
from dataclasses import dataclass

from . import runtime as rt


def format_bytes(value: int) -> str:
    """Render a byte count as a readable size, e.g. ``6.22 GB``."""
    if value >= 1 << 30:
        return f"{value / float(1 << 30):.2f} GB"
    if value >= 1 << 20:
        return f"{value / float(1 << 20):.1f} MB"
    if value >= 1 << 10:
        return f"{value / float(1 << 10):.1f} KB"
    return f"{value} B"


def format_count(value: int) -> str:
    """Group an integer with thousands separators."""
    return f"{value:,}"


@dataclass
class GpuInfo:
    """Read-only snapshot of device properties."""

    platform_name: str = ""
    platform_vendor: str = ""
    platform_version: str = ""
    device_name: str = ""
    device_vendor: str = ""
    device_version: str = ""
    driver_version: str = ""
    opencl_c_version: str = ""
    extensions: str = ""
    compute_units: int = 0
    max_clock: int = 0
    max_work_group: int = 0
    global_memory: int = 0
    local_memory: int = 0
    max_allocation: int = 0
    unified_memory: bool = False
    fp64: bool = False


def _query_bytes(handle, param: int, query) -> bytes:
    """Query a string property: fetch its length first, then its bytes."""
    size = ctypes.c_size_t(0)
    rt.check(query(handle, param, 0, None, ctypes.byref(size)), "query property size")
    buffer = ctypes.create_string_buffer(size.value)
    rt.check(query(handle, param, size.value, buffer, ctypes.byref(size)), "query property value")
    return buffer.raw[: size.value].rstrip(b"\x00")


def _query_string(handle, param: int, query) -> str:
    return _query_bytes(handle, param, query).decode("utf-8", errors="replace")


def _query_uint(handle, param: int, query) -> int:
    value = ctypes.c_uint32(0)
    rt.check(query(handle, param, 4, ctypes.byref(value), None), "query device info")
    return int(value.value)


def _query_ulong(handle, param: int, query) -> int:
    value = ctypes.c_uint64(0)
    rt.check(query(handle, param, 8, ctypes.byref(value), None), "query device info")
    return int(value.value)


def _query_size(handle, param: int, query) -> int:
    """size_t properties are eight bytes on 64-bit; a four-byte read is rejected."""
    value = ctypes.c_size_t(0)
    rt.check(query(handle, param, ctypes.sizeof(value), ctypes.byref(value), None), "query device info")
    return int(value.value)


def _is_amd_platform(platform: int) -> bool:
    """Keep only AMD platforms; this library targets AMD GPUs exclusively."""
    vendor = _query_string(platform, rt.CL_PLATFORM_VENDOR, rt.cl.clGetPlatformInfo).lower()
    name = _query_string(platform, rt.CL_PLATFORM_NAME, rt.cl.clGetPlatformInfo).lower()
    return any("amd" in text or "advanced micro devices" in text for text in (vendor, name))


class GpuBuffer:
    """A device memory buffer, released deterministically and at most once."""

    def __init__(self, mem: int, bytes_: int, owner: "GpuContext"):
        self._mem = mem
        self._bytes = bytes_
        self._owner = owner
        self._closed = False
        owner._track(self)

    def handle(self) -> int:
        """Raw cl_mem handle, for direct calls into the binding layer."""
        self._require_open("get buffer handle")
        return self._mem

    def nbytes(self) -> int:
        """Allocated capacity in bytes."""
        return self._bytes

    def release(self) -> None:
        """Free the buffer; repeated calls are harmless."""
        if not self._closed and self._mem:
            handle = self._mem
            rt.check(rt.cl.clReleaseMemObject(handle), "clReleaseMemObject")
            self._closed = True
            self._mem = 0

    def is_released(self) -> bool:
        return self._closed

    def _require_open(self, what: str) -> None:
        if self._closed:
            raise rt.ReleasedError(f"{what}: buffer has been released and cannot be used.")

    def __enter__(self) -> "GpuBuffer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass

    def __repr__(self) -> str:
        state = "released" if self._closed else "live"
        return f"GpuBuffer({format_bytes(self._bytes)}, {state})"


class GpuProgram:
    """A built program, which may hold several kernel functions."""

    def __init__(self, prog: int, owner: "GpuContext"):
        self._prog = prog
        self._owner = owner
        self._closed = False
        owner._track(self)

    def handle(self) -> int:
        """Raw cl_program handle."""
        self._require_open("get program handle")
        return self._prog

    def is_released(self) -> bool:
        return self._closed

    def _require_open(self, what: str) -> None:
        """Reject access to a released program before a stale handle reaches the driver."""
        if self._closed:
            raise rt.ReleasedError(f"{what}: program has been released and cannot be used.")

    def release(self) -> None:
        if not self._closed and self._prog:
            handle = self._prog
            rt.check(rt.cl.clReleaseProgram(handle), "clReleaseProgram")
            self._closed = True
            self._prog = 0

    def __enter__(self) -> "GpuProgram":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


class GpuKernel:
    """An executable kernel; its argument count is cached at construction."""

    def __init__(self, kern: int, owner: "GpuContext", arg_count: int | None = None):
        self._kern = kern
        self._owner = owner
        self._closed = False
        owner._track(self)
        if arg_count is None:
            self._arg_count = _query_uint(kern, rt.CL_KERNEL_NUM_ARGS, rt.cl.clGetKernelInfo)
        else:
            self._arg_count = int(arg_count)

    def handle(self) -> int:
        """Raw cl_kernel handle."""
        self._require_open("get kernel handle")
        return self._kern

    def arg_count(self) -> int:
        """Cached argument count, so hot-path argument setting never queries the driver."""
        self._require_open("query kernel argument count")
        return self._arg_count

    def is_released(self) -> bool:
        return self._closed

    def _require_open(self, what: str) -> None:
        if self._closed:
            raise rt.ReleasedError(f"{what}: kernel has been released and cannot be used.")

    def release(self) -> None:
        if not self._closed and self._kern:
            handle = self._kern
            rt.check(rt.cl.clReleaseKernel(handle), "clReleaseKernel")
            self._closed = True
            self._kern = 0

    def __enter__(self) -> "GpuKernel":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


def _check_object(buf: GpuBuffer, what: str) -> None:
    """Reject non-buffer inputs first, then check the release state."""
    if not isinstance(buf, GpuBuffer):
        raise TypeError(f"{what}: expected GpuBuffer, got {type(buf).__name__}.")
    buf._require_open(what)


def _check_range(buf: GpuBuffer, offset: int, size: int, what: str) -> bool:
    """Validate ``[offset, offset + size)`` against a buffer's capacity.

    A zero size is a valid no-op; the caller skips the driver call in that case.
    """
    if not isinstance(buf, GpuBuffer):
        raise TypeError(f"{what}: expected GpuBuffer, got {type(buf).__name__}.")
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise rt.ArgumentError(f"{what}: offset must be an int, got {type(offset).__name__}.")
    if isinstance(size, bool) or not isinstance(size, int):
        raise rt.ArgumentError(f"{what}: size must be an int, got {type(size).__name__}.")
    if offset < 0 or size < 0:
        raise rt.ArgumentError(f"{what}: offset={offset} and size={size} must be non-negative.")
    capacity = buf.nbytes()
    if offset + size > capacity:
        raise rt.ArgumentError(
            f"{what}: range [{offset}, {offset + size}) exceeds buffer capacity {capacity} bytes."
        )
    return True


def _require_int(name: str, value) -> None:
    """Reject bool and non-integers before a value reaches a size_t argument."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise rt.ArgumentError(f"{name} must be an int, got {type(value).__name__}.")


class GpuContext:
    """One device context and its command queue; one ``init`` per device."""

    def __init__(self) -> None:
        self._platform = 0
        self._device = 0
        self._context = 0
        self._queue = 0
        self._info = GpuInfo()
        self._ready = False
        self._resources: weakref.WeakSet = weakref.WeakSet()

    def _track(self, resource) -> None:
        """Remember a resource so context release closes it before the context itself."""
        self._resources.add(resource)

    def init(self, device_index: int = 0) -> "GpuContext":
        """Initialize transactionally: clean up first, roll back on any failure."""
        if isinstance(device_index, bool) or not isinstance(device_index, int):
            raise rt.ArgumentError(
                f"device_index must be an int, got {type(device_index).__name__}."
            )
        rt.load_runtime()
        self.release()

        platforms = [item for item in self._enumerate_platforms() if _is_amd_platform(item)]
        if not platforms:
            raise RuntimeError("No AMD OpenCL platform found; check that the GPU driver is installed.")
        devices: list[tuple[int, int]] = []
        for platform in platforms:
            for device in self._enumerate_devices(platform):
                devices.append((platform, device))
        if not devices:
            raise RuntimeError("No AMD GPU device is available; check that the driver is working.")
        if not 0 <= device_index < len(devices):
            names = ", ".join(f"[{i}]" for i in range(len(devices)))
            raise IndexError(
                f"device_index {device_index} out of range; {len(devices)} AMD device(s): {names}."
            )
        self._platform, self._device = devices[device_index]

        err = ctypes.c_int32(0)
        device_list = (ctypes.c_void_p * 1)(ctypes.c_void_p(self._device))
        context = rt.cl.clCreateContext(None, 1, device_list, None, None, ctypes.byref(err))
        self._context = int(context) if context else 0
        try:
            rt.check(err.value, "clCreateContext", rt.DeviceUnavailableError)
            queue = rt.cl.clCreateCommandQueue(self._context, self._device, 0, ctypes.byref(err))
            self._queue = int(queue) if queue else 0
            rt.check(err.value, "clCreateCommandQueue", rt.DeviceUnavailableError)
            self._info = self._collect_info(self._platform, self._device)
            self._ready = True
        except BaseException:
            # Reverse order: queue before context, then reset all state.
            self._release_handles()
            self._reset()
            raise
        return self

    def _release_handles(self) -> None:
        """Release queue then context, clearing each handle as it goes."""
        queue = self._queue
        context = self._context
        self._queue = 0
        self._context = 0
        try:
            if queue:
                rt.check(rt.cl.clReleaseCommandQueue(queue), "clReleaseCommandQueue")
        finally:
            if context:
                rt.check(rt.cl.clReleaseContext(context), "clReleaseContext")

    def _reset(self) -> None:
        """Zero every handle and restore the empty snapshot."""
        self._platform = 0
        self._device = 0
        self._context = 0
        self._queue = 0
        self._info = GpuInfo()
        self._ready = False
        self._resources.clear()

    def _require_ready(self) -> None:
        """Guard shared by all operational methods; handle accessors skip it."""
        if not self._ready:
            raise rt.DeviceUnavailableError(rt.CL_SUCCESS, "device is not ready: call init() first.")

    @staticmethod
    def _enumerate_platforms() -> list[int]:
        count = ctypes.c_uint32(0)
        rt.check(rt.cl.clGetPlatformIDs(0, None, ctypes.byref(count)), "clGetPlatformIDs")
        if count.value == 0:
            return []
        array = (ctypes.c_void_p * count.value)()
        rt.check(rt.cl.clGetPlatformIDs(count.value, array, None), "clGetPlatformIDs")
        return [int(array[i]) for i in range(count.value)]

    @staticmethod
    def _enumerate_devices(platform: int) -> list[int]:
        count = ctypes.c_uint32(0)
        code = rt.cl.clGetDeviceIDs(platform, rt.CL_DEVICE_TYPE_GPU, 0, None, ctypes.byref(count))
        if code == rt.CL_DEVICE_NOT_FOUND or (code == rt.CL_SUCCESS and count.value == 0):
            return []
        rt.check(code, "clGetDeviceIDs")
        array = (ctypes.c_void_p * count.value)()
        rt.check(rt.cl.clGetDeviceIDs(platform, rt.CL_DEVICE_TYPE_GPU, count.value, array, None),
                 "clGetDeviceIDs")
        return [int(array[i]) for i in range(count.value)]

    @staticmethod
    def list_devices() -> list[tuple[str, str]]:
        """List AMD GPU names for selecting a device index."""
        rt.load_runtime()
        result: list[tuple[str, str]] = []
        for platform in GpuContext._enumerate_platforms():
            if not _is_amd_platform(platform):
                continue
            platform_name = _query_string(platform, rt.CL_PLATFORM_NAME, rt.cl.clGetPlatformInfo)
            for device in GpuContext._enumerate_devices(platform):
                name = _query_string(device, rt.CL_DEVICE_NAME, rt.cl.clGetDeviceInfo)
                result.append((platform_name, name))
        return result

    @staticmethod
    def _collect_info(platform: int, device: int) -> GpuInfo:
        info = GpuInfo()
        info.platform_name = _query_string(platform, rt.CL_PLATFORM_NAME, rt.cl.clGetPlatformInfo)
        info.platform_vendor = _query_string(platform, rt.CL_PLATFORM_VENDOR, rt.cl.clGetPlatformInfo)
        info.platform_version = _query_string(platform, rt.CL_PLATFORM_VERSION, rt.cl.clGetPlatformInfo)
        info.device_name = _query_string(device, rt.CL_DEVICE_NAME, rt.cl.clGetDeviceInfo)
        info.device_vendor = _query_string(device, rt.CL_DEVICE_VENDOR, rt.cl.clGetDeviceInfo)
        info.device_version = _query_string(device, rt.CL_DEVICE_VERSION, rt.cl.clGetDeviceInfo)
        info.driver_version = _query_string(device, rt.CL_DEVICE_DRIVER_VERSION, rt.cl.clGetDeviceInfo)
        info.opencl_c_version = _query_string(device, rt.CL_DEVICE_OPENCL_C_VERSION, rt.cl.clGetDeviceInfo)
        info.extensions = _query_string(device, rt.CL_DEVICE_EXTENSIONS, rt.cl.clGetDeviceInfo)
        info.compute_units = _query_uint(device, rt.CL_DEVICE_MAX_COMPUTE_UNITS, rt.cl.clGetDeviceInfo)
        info.max_clock = _query_uint(device, rt.CL_DEVICE_MAX_CLOCK_FREQUENCY, rt.cl.clGetDeviceInfo)
        info.max_work_group = _query_size(device, rt.CL_DEVICE_MAX_WORK_GROUP_SIZE, rt.cl.clGetDeviceInfo)
        info.global_memory = _query_ulong(device, rt.CL_DEVICE_GLOBAL_MEM_SIZE, rt.cl.clGetDeviceInfo)
        info.local_memory = _query_ulong(device, rt.CL_DEVICE_LOCAL_MEM_SIZE, rt.cl.clGetDeviceInfo)
        info.max_allocation = _query_ulong(device, rt.CL_DEVICE_MAX_MEM_ALLOC_SIZE, rt.cl.clGetDeviceInfo)
        info.unified_memory = _query_uint(device, rt.CL_DEVICE_HOST_UNIFIED_MEMORY,
                                          rt.cl.clGetDeviceInfo) != 0
        info.fp64 = _query_ulong(device, rt.CL_DEVICE_DOUBLE_FP_CONFIG, rt.cl.clGetDeviceInfo) != 0
        return info

    def info(self) -> GpuInfo:
        """Device snapshot; empty before init or after a rolled-back init."""
        return self._info

    def build(self, source: str, options: str = "") -> GpuProgram:
        """Build OpenCL C source, raising BuildError with the driver log on failure."""
        self._require_ready()
        raw = source.encode("utf-8")
        count = ctypes.c_uint32(1)
        strings = (ctypes.c_char_p * 1)(raw)
        lengths = (ctypes.c_size_t * 1)(len(raw))
        err = ctypes.c_int32(0)
        program = rt.cl.clCreateProgramWithSource(self._context, count.value, strings, lengths,
                                                  ctypes.byref(err))
        rt.check(err.value, "clCreateProgramWithSource")
        if not program:
            raise rt.GpuError(rt.CL_SUCCESS, "clCreateProgramWithSource returned a null program")
        devices = (ctypes.c_void_p * 1)(ctypes.c_void_p(self._device))
        code = rt.cl.clBuildProgram(program, 1, devices, options.encode("utf-8") or None, None, None)
        if code != rt.CL_SUCCESS:
            log = self._build_log(program)
            rt.cl.clReleaseProgram(program)
            raise rt.BuildError(code, "OpenCL kernel build failed", log)
        return GpuProgram(program, self)

    def _build_log(self, program: int) -> str:
        """Fetch the driver build log, the most useful detail on a failed build."""
        size = ctypes.c_size_t(0)
        code = rt.cl.clGetProgramBuildInfo(program, self._device, rt.CL_PROGRAM_BUILD_LOG, 0, None,
                                           ctypes.byref(size))
        if code != rt.CL_SUCCESS or size.value == 0:
            return "(driver returned no build log)"
        buffer = ctypes.create_string_buffer(size.value)
        rt.cl.clGetProgramBuildInfo(program, self._device, rt.CL_PROGRAM_BUILD_LOG, size.value, buffer,
                                    ctypes.byref(size))
        return buffer.raw[: size.value].rstrip(b"\x00").decode("utf-8", errors="replace")

    def get_kernel(self, program: GpuProgram, name: str) -> GpuKernel:
        """Fetch a kernel by name; a bad name is included in the error."""
        self._require_ready()
        program._require_open("get kernel")
        err = ctypes.c_int32(0)
        handle = rt.cl.clCreateKernel(program.handle(), name.encode("utf-8"), ctypes.byref(err))
        if err.value != rt.CL_SUCCESS:
            raise rt.GpuError(err.value, f"create kernel {name}")
        if not handle:
            raise rt.GpuError(rt.CL_SUCCESS, f"create kernel {name}: driver returned a null handle")
        return GpuKernel(handle, self)

    def alloc_buffer(self, size: int, flags: int = rt.CL_MEM_READ_WRITE) -> GpuBuffer:
        """Allocate device memory; the returned object owns its release."""
        self._require_ready()
        if isinstance(size, bool) or not isinstance(size, int):
            raise rt.ArgumentError(f"buffer size must be an int, got {type(size).__name__}.")
        if size < 0:
            raise rt.ArgumentError(f"buffer size must be non-negative, got {size}.")
        err = ctypes.c_int32(0)
        mem = rt.cl.clCreateBuffer(self._context, flags, size, None, ctypes.byref(err))
        rt.check(err.value, f"allocate {format_bytes(size)} of device memory")
        if not mem:
            raise rt.GpuError(rt.CL_SUCCESS, "clCreateBuffer returned a null memory object")
        return GpuBuffer(mem, size, self)

    def upload(self, buf: GpuBuffer, data, size: int | None = None, offset: int = 0) -> None:
        """Blocking upload from any object supporting the buffer protocol."""
        self._require_ready()
        _check_object(buf, "write buffer")
        try:
            view = memoryview(data)
        except TypeError as exc:
            raise TypeError(
                f"upload data must support the buffer protocol, got {type(data).__name__}."
            ) from exc
        if view.itemsize != 1:
            view = view.cast("B")
        raw = view.tobytes()
        if size is None:
            size = len(raw)
        _check_range(buf, offset, size, "write buffer")
        if size == 0:
            return
        rt.check(rt.cl.clEnqueueWriteBuffer(self._queue, buf.handle(), rt.CL_TRUE, offset, size,
                                            ctypes.c_char_p(raw), 0, None, None), "upload data")

    def download(self, buf: GpuBuffer, size: int | None = None, offset: int = 0) -> bytes:
        """Blocking download; without a size, read from offset to the end."""
        self._require_ready()
        _check_object(buf, "read buffer")
        if size is None:
            size = buf.nbytes() - offset
        _check_range(buf, offset, size, "read buffer")
        if size == 0:
            return b""
        out = ctypes.create_string_buffer(size)
        rt.check(rt.cl.clEnqueueReadBuffer(self._queue, buf.handle(), rt.CL_TRUE, offset, size, out, 0,
                                           None, None), "download data")
        return out.raw[:size]

    def copy_buffer(self, src: GpuBuffer, dst: GpuBuffer, nbytes: int,
                    src_offset: int = 0, dst_offset: int = 0) -> None:
        """Blocking device-to-device copy; both ranges are checked independently."""
        self._require_ready()
        _check_object(src, "copy source")
        _check_object(dst, "copy target")
        _check_range(src, src_offset, nbytes, "copy source")
        _check_range(dst, dst_offset, nbytes, "copy target")
        if nbytes == 0:
            return
        # OpenCL order is (src_offset, dst_offset, cb); the three size_t args are not interchangeable.
        rt.check(rt.cl.clEnqueueCopyBuffer(self._queue, src.handle(), dst.handle(),
                                           src_offset, dst_offset, nbytes, 0, None, None), "copy buffer")
        rt.check(rt.cl.clFinish(self._queue), "clFinish (copy)")

    def fill_buffer(self, buf: GpuBuffer, pattern: int, nbytes: int | None = None,
                    offset: int = 0) -> None:
        """Fill a range with a 4-byte unsigned pattern, blocking."""
        self._require_ready()
        _check_object(buf, "fill buffer")
        if isinstance(pattern, bool) or not isinstance(pattern, int):
            raise rt.ArgumentError(f"fill pattern must be an int, got {type(pattern).__name__}.")
        if not 0 <= pattern <= 0xFFFFFFFF:
            raise rt.ArgumentError(f"fill pattern {pattern} is outside the 32-bit unsigned range.")
        if nbytes is None:
            nbytes = buf.nbytes() - offset
        _check_range(buf, offset, nbytes, "fill buffer")
        if nbytes == 0:
            return
        pattern = ctypes.c_uint32(pattern)
        rt.check(rt.cl.clEnqueueFillBuffer(self._queue, buf.handle(), ctypes.byref(pattern), 4,
                                           offset, nbytes, 0, None, None), "fill buffer")

    def _check_arg_index(self, kernel: GpuKernel, index: int) -> None:
        """Check argument index against the count cached when the kernel was built."""
        kernel._require_open("set kernel argument")
        if isinstance(index, bool) or not isinstance(index, int):
            raise rt.ArgumentError(f"argument index must be an int, got {type(index).__name__}.")
        total = kernel.arg_count()
        if not 0 <= index < total:
            raise IndexError(f"argument index {index} out of range; kernel declares {total} argument(s).")

    def set_arg(self, kernel: GpuKernel, index: int, value) -> None:
        """Set a buffer, int or float argument, encoded by Python type."""
        self._require_ready()
        self._check_arg_index(kernel, index)
        if isinstance(value, GpuBuffer):
            value._require_open("set kernel argument")
            payload = ctypes.c_void_p(value.handle())
        elif isinstance(value, bool):
            raise TypeError("bool does not map to a kernel argument; use int or float explicitly.")
        elif isinstance(value, int):
            if 0 <= value < (1 << 32):
                payload = ctypes.c_uint32(value)
            elif -(1 << 31) <= value < 0:
                payload = ctypes.c_int32(value)
            else:
                raise OverflowError(f"integer {value} is outside the 32-bit range.")
        elif isinstance(value, float):
            payload = ctypes.c_float(value)
        else:
            raise TypeError(
                f"unsupported argument type {type(value).__name__}; expected GpuBuffer, int or float."
            )
        rt.check(rt.cl.clSetKernelArg(kernel.handle(), index, ctypes.sizeof(payload),
                                      ctypes.byref(payload)), f"set argument {index}")

    def set_local_arg(self, kernel: GpuKernel, index: int, size: int) -> None:
        """Give the byte size of a ``__local`` argument; the driver allocates it.

        Local arguments pass a size instead of an address, so they need their own method.
        """
        self._require_ready()
        self._check_arg_index(kernel, index)
        if isinstance(size, bool) or not isinstance(size, int):
            raise rt.ArgumentError(f"local argument size must be an int, got {type(size).__name__}.")
        if size <= 0:
            raise ValueError("local argument size must be greater than zero.")
        rt.check(rt.cl.clSetKernelArg(kernel.handle(), index, size, None),
                 f"set local argument {index}")

    def set_arg_wide(self, kernel: GpuKernel, index: int, value, kind: str) -> None:
        """Encode an int64, uint64 or double argument as eight native-order bytes."""
        self._require_ready()
        self._check_arg_index(kernel, index)
        if kind == "int64":
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError("int64 accepts integers only (not bool).")
            if not -(1 << 63) <= value < (1 << 63):
                raise OverflowError(f"integer {value} is outside the int64 range.")
            payload = ctypes.c_int64(value)
        elif kind == "uint64":
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError("uint64 accepts non-negative integers only (not bool).")
            if not 0 <= value < (1 << 64):
                raise OverflowError(f"integer {value} is outside the uint64 range.")
            payload = ctypes.c_uint64(value)
        elif kind == "double":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("double accepts float or int (not bool).")
            payload = ctypes.c_double(float(value))
        else:
            raise rt.ArgumentError(
                f"unsupported wide argument type {kind!r}; expected int64, uint64 or double."
            )
        rt.check(rt.cl.clSetKernelArg(kernel.handle(), index, ctypes.sizeof(payload),
                                      ctypes.byref(payload)), f"set wide argument {index}")

    def launch(self, kernel: GpuKernel, global_size: int, local_size: int | None = None) -> None:
        """One-dimensional launch; global size is rounded up to a multiple of local."""
        self._require_ready()
        kernel._require_open("launch kernel")
        _require_int("global_size", global_size)
        if global_size <= 0:
            raise ValueError("global_size must be greater than zero.")
        if local_size is None:
            local_size = min(256, max(1, self._info.max_work_group))
        _require_int("local_size", local_size)
        if local_size <= 0:
            raise ValueError("local_size must be greater than zero.")
        if self._info.max_work_group and local_size > self._info.max_work_group:
            raise ValueError(
                f"local_size {local_size} exceeds the device limit {self._info.max_work_group}."
            )
        rounded = ((global_size + local_size - 1) // local_size) * local_size
        global_ptr = (ctypes.c_size_t * 1)(rounded)
        local_ptr = (ctypes.c_size_t * 1)(local_size)
        rt.check(rt.cl.clEnqueueNDRangeKernel(self._queue, kernel.handle(), 1, None, global_ptr,
                                              local_ptr, 0, None, None), "launch kernel")

    def launch_2d(self, kernel: GpuKernel, gx: int, gy: int, lx: int, ly: int) -> None:
        """Two-dimensional launch; each global dimension must divide by its local one."""
        self._require_ready()
        kernel._require_open("launch 2D kernel")
        for name, value in (("gx", gx), ("gy", gy), ("lx", lx), ("ly", ly)):
            _require_int(name, value)
        if gx <= 0 or gy <= 0 or lx <= 0 or ly <= 0:
            raise ValueError("2D launch dimensions must all be greater than zero.")
        if gx % lx != 0 or gy % ly != 0:
            raise ValueError(f"global ({gx}, {gy}) must be a multiple of local ({lx}, {ly}).")
        if self._info.max_work_group and lx * ly > self._info.max_work_group:
            raise ValueError(f"work group {lx * ly} exceeds the device limit {self._info.max_work_group}.")
        offsets = (ctypes.c_size_t * 2)(0, 0)
        globals_ = (ctypes.c_size_t * 2)(gx, gy)
        locals_ = (ctypes.c_size_t * 2)(lx, ly)
        rt.check(rt.cl.clEnqueueNDRangeKernel(self._queue, kernel.handle(), 2, offsets, globals_,
                                              locals_, 0, None, None), "launch 2D kernel")

    def launch_3d(self, kernel: GpuKernel, gx: int, gy: int, gz: int,
                  lx: int, ly: int, lz: int) -> None:
        """Three-dimensional launch; divide evenly and keep the group within the device limit."""
        self._require_ready()
        kernel._require_open("launch 3D kernel")
        dims = {"gx": gx, "gy": gy, "gz": gz, "lx": lx, "ly": ly, "lz": lz}
        for name, value in dims.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise rt.ArgumentError(f"3D dimension {name} must be an int, got {type(value).__name__}.")
            if value <= 0:
                raise rt.ArgumentError(f"3D dimension {name} must be greater than zero, got {value}.")
        if gx % lx != 0 or gy % ly != 0 or gz % lz != 0:
            raise rt.ArgumentError(
                f"global ({gx}, {gy}, {gz}) must be a multiple of local ({lx}, {ly}, {lz})."
            )
        workgroup = lx * ly * lz
        if self._info.max_work_group and workgroup > self._info.max_work_group:
            raise rt.ArgumentError(
                f"3D work group {workgroup} exceeds the device limit {self._info.max_work_group}."
            )
        offsets = (ctypes.c_size_t * 3)(0, 0, 0)
        globals_ = (ctypes.c_size_t * 3)(gx, gy, gz)
        locals_ = (ctypes.c_size_t * 3)(lx, ly, lz)
        rt.check(rt.cl.clEnqueueNDRangeKernel(self._queue, kernel.handle(), 3, offsets, globals_,
                                              locals_, 0, None, None), "launch 3D kernel")

    def work_group_limit(self, kernel: GpuKernel) -> int:
        """Query this kernel's local work-group limit on the current device."""
        self._require_ready()
        kernel._require_open("query work group limit")
        value = ctypes.c_size_t(0)
        rt.check(rt.cl.clGetKernelWorkGroupInfo(kernel.handle(), self._device,
                                                rt.CL_KERNEL_WORK_GROUP_SIZE,
                                                ctypes.sizeof(value), ctypes.byref(value),
                                                None), "query work group limit")
        return int(value.value)

    def synchronize(self) -> None:
        """Wait for everything currently enqueued to finish."""
        self._require_ready()
        rt.check(rt.cl.clFinish(self._queue), "clFinish")

    def time_it(self, task, *args, **kwargs) -> float:
        """Run ``task``, synchronize, and return elapsed milliseconds.

        If the task raises and clFinish also fails, the task's original exception
        wins and the sync error is attached as ``__cause__``.
        """
        self._require_ready()
        t0 = time.perf_counter()
        try:
            task(*args, **kwargs)
        except BaseException as original:
            t1 = time.perf_counter()
            try:
                rt.check(rt.cl.clFinish(self._queue), "clFinish (time_it)")
            except BaseException as sync_error:
                raise original from sync_error
            raise
        t1 = time.perf_counter()
        rt.check(rt.cl.clFinish(self._queue), "clFinish (time_it)")
        return (t1 - t0) * 1000.0

    def queue(self) -> int:
        """Raw cl_command_queue handle; returns 0 after release without a readiness check."""
        return self._queue

    def device(self) -> int:
        """Raw cl_device_id handle; returns 0 after release."""
        return self._device

    def context(self) -> int:
        """Raw cl_context handle; returns 0 after release."""
        return self._context

    def release(self) -> None:
        """Release owned resources, queue and context; repeated calls are harmless."""
        first_error = None
        for resource in list(self._resources):
            try:
                resource.release()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        try:
            self._release_handles()
        finally:
            self._reset()
        if first_error is not None:
            raise first_error

    def __enter__(self) -> "GpuContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass

    def __repr__(self) -> str:
        if not self._ready:
            return "GpuContext(uninitialized)"
        return f"GpuContext({self._info.device_name}, {self._info.compute_units} CUs)"
