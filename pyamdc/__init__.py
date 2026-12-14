"""PyAMDC：用 Python 调用 AMD 显卡做计算，接口与 C++ 版 AMDC 一一对应。

最小用法：

    from pyamdc import GpuContext, BASIC_KERNELS

    with GpuContext().F_初始化(0) as gpu:
        program = gpu.F_编译(BASIC_KERNELS)
        kernel = gpu.F_取内核(program, "saxpy")
        dev_x = gpu.F_分配显存(n * 4)
        gpu.F_上传(dev_x, x.tobytes())
        gpu.F_设置参数(kernel, 0, dev_x)
        gpu.F_启动(kernel, n, 256)
        gpu.F_同步()
"""

from .gpu import (
    GpuBuffer,
    GpuContext,
    GpuInfo,
    GpuKernel,
    GpuProgram,
    F_格式化字节,
    F_格式化数量,
)
from .kernels import BASIC_KERNELS
from .runtime import (
    CL_MEM_READ_ONLY,
    CL_MEM_READ_WRITE,
    CL_MEM_WRITE_ONLY,
    F_加载运行库,
    F_检查,
    F_错误说明,
    编译错误,
    显卡错误,
)

__all__ = [
    "GpuContext",
    "GpuBuffer",
    "GpuProgram",
    "GpuKernel",
    "GpuInfo",
    "F_格式化字节",
    "F_格式化数量",
    "BASIC_KERNELS",
    "显卡错误",
    "编译错误",
    "F_错误说明",
    "F_检查",
    "F_加载运行库",
    "CL_MEM_READ_WRITE",
    "CL_MEM_READ_ONLY",
    "CL_MEM_WRITE_ONLY",
]
