"""OpenCL binding layer: loads the runtime, declares prototypes, translates error codes.

No pyopencl or installed SDK is required.
"""

from __future__ import annotations

import ctypes
import os
import threading

# Return codes
CL_SUCCESS = 0
CL_DEVICE_NOT_FOUND = -1
CL_MEM_OBJECT_ALLOCATION_FAILURE = -4
CL_OUT_OF_RESOURCES = -5
CL_OUT_OF_HOST_MEMORY = -6
CL_BUILD_PROGRAM_FAILURE = -11
CL_INVALID_VALUE = -30
CL_INVALID_PLATFORM = -32
CL_INVALID_DEVICE = -33
CL_INVALID_CONTEXT = -34
CL_INVALID_MEM_OBJECT = -38
CL_INVALID_BINARY = -42
CL_INVALID_BUILD_OPTIONS = -43
CL_INVALID_PROGRAM = -44
CL_INVALID_KERNEL_NAME = -46
CL_INVALID_KERNEL = -48
CL_INVALID_ARG_INDEX = -49
CL_INVALID_ARG_VALUE = -50
CL_INVALID_ARG_SIZE = -51

# Device types and query parameters used by this library
CL_DEVICE_TYPE_GPU = 1 << 2
CL_DEVICE_TYPE_ALL = 0xFFFFFFFF

CL_PLATFORM_NAME = 0x0902
CL_PLATFORM_VENDOR = 0x0903
CL_PLATFORM_VERSION = 0x0901

CL_DEVICE_NAME = 0x102B
CL_DEVICE_VENDOR = 0x102C
CL_DEVICE_VERSION = 0x102F
CL_DEVICE_DRIVER_VERSION = 0x102D
CL_DEVICE_OPENCL_C_VERSION = 0x103D
CL_DEVICE_EXTENSIONS = 0x1030
CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C
CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004
CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F
CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010
CL_DEVICE_LOCAL_MEM_SIZE = 0x1023
CL_DEVICE_HOST_UNIFIED_MEMORY = 0x1035
CL_DEVICE_DOUBLE_FP_CONFIG = 0x1032

# Memory object flags
CL_MEM_READ_WRITE = 1 << 0
CL_MEM_WRITE_ONLY = 1 << 1
CL_MEM_READ_ONLY = 1 << 2
CL_MEM_COPY_HOST_PTR = 1 << 5

# Program and kernel query parameters
CL_PROGRAM_BUILD_LOG = 0x1183
CL_KERNEL_WORK_GROUP_SIZE = 0x11B0
CL_KERNEL_NUM_ARGS = 0x1191
CL_TRUE = 1
CL_FALSE = 0

_ERROR_TEXT = {
    0: "success",
    -1: "device not found",
    -4: "device memory allocation failed",
    -5: "out of device resources",
    -6: "out of host memory",
    -11: "kernel build failed",
    -30: "invalid argument value",
    -32: "invalid platform",
    -33: "invalid device",
    -34: "invalid context",
    -38: "invalid memory object",
    -42: "invalid program binary",
    -43: "invalid build options",
    -44: "invalid program",
    -46: "kernel function name does not exist",
    -48: "invalid kernel",
    -49: "argument index out of range",
    -50: "invalid argument value",
    -51: "argument size mismatch",
}


class GpuError(RuntimeError):
    """A failed OpenCL call, carrying the code, reason and call site."""

    def __init__(self, code: int, what: str):
        self.code = code
        self.what = what
        if code == CL_SUCCESS:
            # Message-only form, reused by argument and lifecycle errors.
            super().__init__(what)
        else:
            super().__init__(f"[OpenCL error] {what}: {error_text(code)} (code {code})")


class BuildError(GpuError):
    """A kernel build failure, with the driver's compiler log attached."""

    def __init__(self, code: int, what: str, log: str):
        self.log = log
        super().__init__(code, what)
        self.args = (f"{self.args[0]}\n{log}",)


class ArgumentError(GpuError, ValueError):
    """A Python-side argument violation; also a ValueError for ergonomic handling."""

    def __init__(self, what: str):
        super().__init__(CL_SUCCESS, what)


class ReleasedError(GpuError, ValueError):
    """Access to a released resource; also a ValueError."""

    def __init__(self, what: str):
        super().__init__(CL_SUCCESS, what)


class DeviceUnavailableError(GpuError):
    """The context is not ready or initialization failed; keeps the driver code."""

    def __init__(self, code: int, what: str):
        super().__init__(code, what)


def error_text(code: int) -> str:
    """Translate an error code to readable text; unknown codes are reported verbatim."""
    return _ERROR_TEXT.get(code, "unknown error")


def check(code: int, what: str, error_type: type = GpuError) -> None:
    """Raise on a non-zero return code.

    ``error_type`` must be constructible as ``(code, what)``; it changes the
    exception class only, not the meaning of the code or call site.
    """
    if code != CL_SUCCESS:
        raise error_type(code, what)


class _Runtime:
    """Function pointer table; all calls go through its attributes after loading."""

    def __init__(self) -> None:
        self.dll = None
        self.loaded = False
        self._lock = threading.Lock()

    def load(self, preferred: str | None = None) -> None:
        """Load the OpenCL library and bind prototypes.

        Uses double-checked locking so concurrent callers bind once on success;
        on failure the lock is released and ``loaded`` stays False for a retry.
        """
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            if preferred is not None:
                names = [preferred]
            elif os.name == "nt":
                names = ["OpenCL.dll", "amdocl64.dll"]
            else:
                names = ["libOpenCL.so.1", "libOpenCL.so"]
            problems: list[str] = []
            for name in names:
                try:
                    lib = ctypes.WinDLL(name) if os.name == "nt" else ctypes.CDLL(name)
                except OSError as exc:
                    problems.append(f"{name} ({exc})")
                    continue
                self._bind(lib)
                self.dll = lib
                self.loaded = True
                return
            raise RuntimeError("failed to load the OpenCL runtime; tried: " + ", ".join(problems))

    def _bind(self, lib) -> None:
        """Declare prototypes with full types so 64-bit pointers are never truncated."""
        vp = ctypes.c_void_p
        ci = ctypes.c_int32
        cu = ctypes.c_uint32
        cul = ctypes.c_uint64
        sz = ctypes.c_size_t

        def fn(name, restype, argtypes):
            try:
                handle = getattr(lib, name)
            except AttributeError as exc:
                raise RuntimeError(
                    f"the OpenCL runtime is missing required function {name}"
                ) from exc
            handle.restype = restype
            handle.argtypes = argtypes
            setattr(self, name, handle)

        fn("clGetPlatformIDs", ci, [cu, ctypes.POINTER(vp), ctypes.POINTER(cu)])
        fn("clGetPlatformInfo", ci, [vp, cu, sz, vp, ctypes.POINTER(sz)])
        fn("clGetDeviceIDs", ci, [vp, cul, cu, ctypes.POINTER(vp), ctypes.POINTER(cu)])
        fn("clGetDeviceInfo", ci, [vp, cu, sz, vp, ctypes.POINTER(sz)])
        fn("clCreateContext", vp, [vp, cu, ctypes.POINTER(vp), vp, vp, ctypes.POINTER(ci)])
        fn("clCreateCommandQueue", vp, [vp, vp, cul, ctypes.POINTER(ci)])
        fn("clCreateProgramWithSource", vp, [vp, cu, ctypes.POINTER(ctypes.c_char_p),
                                             ctypes.POINTER(sz), ctypes.POINTER(ci)])
        fn("clBuildProgram", ci, [vp, cu, ctypes.POINTER(vp), ctypes.c_char_p, vp, vp])
        fn("clGetProgramBuildInfo", ci, [vp, vp, cu, sz, vp, ctypes.POINTER(sz)])
        fn("clCreateKernel", vp, [vp, ctypes.c_char_p, ctypes.POINTER(ci)])
        fn("clGetKernelInfo", ci, [vp, cu, sz, vp, ctypes.POINTER(sz)])
        fn("clSetKernelArg", ci, [vp, cu, sz, vp])
        fn("clCreateBuffer", vp, [vp, cul, sz, vp, ctypes.POINTER(ci)])
        fn("clEnqueueWriteBuffer", ci, [vp, vp, cu, sz, sz, vp, cu, vp, vp])
        fn("clEnqueueReadBuffer", ci, [vp, vp, cu, sz, sz, vp, cu, vp, vp])
        fn("clEnqueueCopyBuffer", ci, [vp, vp, vp, sz, sz, sz, cu, vp, vp])
        fn("clEnqueueFillBuffer", ci, [vp, vp, vp, sz, sz, sz, cu, vp, vp])
        fn("clEnqueueNDRangeKernel", ci, [vp, vp, cu, ctypes.POINTER(sz), ctypes.POINTER(sz),
                                          ctypes.POINTER(sz), cu, vp, vp])
        fn("clFinish", ci, [vp])
        fn("clReleaseKernel", ci, [vp])
        fn("clReleaseProgram", ci, [vp])
        fn("clReleaseMemObject", ci, [vp])
        fn("clReleaseCommandQueue", ci, [vp])
        fn("clReleaseContext", ci, [vp])
        fn("clGetKernelWorkGroupInfo", ci, [vp, vp, cu, sz, vp, ctypes.POINTER(sz)])


# The single runtime table; after load_runtime() succeeds, call cl.<fn>(...).
cl = _Runtime()


def load_runtime(preferred: str | None = None) -> None:
    """Load the OpenCL runtime, trying defaults when preferred is None."""
    cl.load(preferred)
