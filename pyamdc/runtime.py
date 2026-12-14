"""OpenCL 运行时接入层：用 ctypes 直接绑定 OpenCL.dll，不依赖 pyopencl，也不需要安装 SDK。

这一层的职责和 C++ 版 AMDC 的 cl_runtime 一致：加载动态库、声明函数原型、翻译错误码。
"""

from __future__ import annotations

import ctypes
import os

# ---- 返回值 ----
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

# ---- 设备类型与查询项，只列出本库用到的那部分 ----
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

# ---- 内存对象标志 ----
CL_MEM_READ_WRITE = 1 << 0
CL_MEM_WRITE_ONLY = 1 << 1
CL_MEM_READ_ONLY = 1 << 2
CL_MEM_COPY_HOST_PTR = 1 << 5

# ---- 程序与内核查询项 ----
CL_PROGRAM_BUILD_LOG = 0x1183
CL_KERNEL_WORK_GROUP_SIZE = 0x11B0
CL_KERNEL_NUM_ARGS = 0x1191
CL_TRUE = 1
CL_FALSE = 0

_ERROR_TEXT = {
    0: "成功",
    -1: "找不到设备",
    -4: "显存分配失败",
    -5: "设备资源不足",
    -6: "主机内存不足",
    -11: "内核编译失败",
    -30: "参数取值非法",
    -32: "平台无效",
    -33: "设备无效",
    -34: "上下文无效",
    -38: "内存对象无效",
    -42: "程序二进制无效",
    -43: "编译选项非法",
    -44: "程序无效",
    -46: "内核函数名不存在",
    -48: "内核无效",
    -49: "参数序号越界",
    -50: "参数值非法",
    -51: "参数大小不匹配",
}


class 显卡错误(RuntimeError):
    """OpenCL 调用失败：带上错误码、中文原因和出错的调用点，便于定位。"""

    def __init__(self, code: int, what: str):
        self.code = code
        self.what = what
        super().__init__(f"[OpenCL 错误] {what}：{F_错误说明(code)}（错误码 {code}）")


class 编译错误(显卡错误):
    """内核编译失败：除错误码外还带上驱动返回的编译日志。"""

    def __init__(self, code: int, what: str, log: str):
        self.log = log
        super().__init__(code, what)
        self.args = (f"{self.args[0]}\n{log}",)


def F_错误说明(code: int) -> str:
    """把错误码翻成可读文字，未收录的码原样报告。"""
    return _ERROR_TEXT.get(code, "未知错误")


def F_检查(code: int, what: str) -> None:
    """检查返回值，失败时抛显卡错误，避免错误码一路传到业务代码里。"""
    if code != CL_SUCCESS:
        raise 显卡错误(code, what)


class _Runtime:
    """函数指针表：加载成功后所有调用都走这里的属性。"""

    def __init__(self) -> None:
        self.dll = None
        self.loaded = False

    def load(self, preferred: str | None = None) -> None:
        """加载 OpenCL 动态库并声明函数原型，失败时抛 RuntimeError 说明尝试过哪些名字。"""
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
                problems.append(f"{name}（{exc}）")
                continue
            self._bind(lib)
            self.dll = lib
            self.loaded = True
            return
        raise RuntimeError("加载 OpenCL 运行库失败，已尝试：" + "、".join(problems))

    def _bind(self, lib) -> None:
        """逐个声明本库用到的函数原型，参数类型写全才不会在 64 位下截断指针。"""
        vp = ctypes.c_void_p
        ci = ctypes.c_int32
        cu = ctypes.c_uint32
        cul = ctypes.c_uint64
        sz = ctypes.c_size_t

        def fn(name, restype, argtypes):
            handle = getattr(lib, name)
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
        fn("clEnqueueNDRangeKernel", ci, [vp, vp, cu, ctypes.POINTER(sz), ctypes.POINTER(sz),
                                          ctypes.POINTER(sz), cu, vp, vp])
        fn("clFinish", ci, [vp])
        fn("clReleaseKernel", ci, [vp])
        fn("clReleaseProgram", ci, [vp])
        fn("clReleaseMemObject", ci, [vp])
        fn("clReleaseCommandQueue", ci, [vp])
        fn("clReleaseContext", ci, [vp])
        fn("clGetKernelWorkGroupInfo", ci, [vp, vp, cu, sz, vp, ctypes.POINTER(sz)])


# 全局唯一的运行时表，F_加载运行库 成功后即可使用 cl.clGetPlatformIDs(...)。
cl = _Runtime()


def F_加载运行库(preferred: str | None = None) -> None:
    """加载 OpenCL 运行库，参数为空时按默认顺序尝试；失败抛 RuntimeError。"""
    cl.load(preferred)
