"""PyAMDC: call AMD GPUs from plain Python.

    from pyamdc import GpuContext, BASIC_KERNELS

    with GpuContext().init(0) as gpu:
        program = gpu.build(BASIC_KERNELS)
        kernel = gpu.get_kernel(program, "saxpy")
        dev_x = gpu.alloc_buffer(n * 4)
        gpu.upload(dev_x, x.tobytes())
        gpu.set_arg(kernel, 0, dev_x)
        gpu.launch(kernel, n, 256)
        gpu.synchronize()
"""

from .gpu import (
    GpuBuffer,
    GpuContext,
    GpuInfo,
    GpuKernel,
    GpuProgram,
    format_bytes,
    format_count,
)
from .kernels import AI_KERNELS, BASIC_KERNELS
from .runtime import (
    CL_MEM_READ_ONLY,
    CL_MEM_READ_WRITE,
    CL_MEM_WRITE_ONLY,
    load_runtime,
    check,
    error_text,
    ArgumentError,
    ReleasedError,
    DeviceUnavailableError,
    BuildError,
    GpuError,
)

__all__ = [
    "GpuContext",
    "GpuBuffer",
    "GpuProgram",
    "GpuKernel",
    "GpuInfo",
    "format_bytes",
    "format_count",
    "BASIC_KERNELS",
    "AI_KERNELS",
    "GpuError",
    "BuildError",
    "ArgumentError",
    "ReleasedError",
    "DeviceUnavailableError",
    "error_text",
    "check",
    "load_runtime",
    "CL_MEM_READ_WRITE",
    "CL_MEM_READ_ONLY",
    "CL_MEM_WRITE_ONLY",
]
