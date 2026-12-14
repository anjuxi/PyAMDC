"""GPU 上下文封装：设备枚举、上下文与队列、程序编译、缓冲区、内核启动。

对外只暴露 GpuContext 和四个资源对象，调用方拿不到 ctypes 细节也能完成一次完整的 GPU 计算。
内部对能在接口层挡掉的错误一律直接抛异常，挡不掉的（内核签名、字节数）在文档里写明责任。
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

from . import runtime as rt


def F_格式化字节(value: int) -> str:
    """字节数转易读容量，例如 6.22 GB。"""
    if value >= 1 << 30:
        return f"{value / float(1 << 30):.2f} GB"
    if value >= 1 << 20:
        return f"{value / float(1 << 20):.1f} MB"
    if value >= 1 << 10:
        return f"{value / float(1 << 10):.1f} KB"
    return f"{value} B"


def F_格式化数量(value: int) -> str:
    """整数加千位分隔符，例如 16,777,216。"""
    return f"{value:,}"


@dataclass
class GpuInfo:
    """设备关键信息，只读快照。"""

    平台名: str = ""
    平台厂商: str = ""
    平台版本: str = ""
    设备名: str = ""
    设备厂商: str = ""
    设备版本: str = ""
    驱动版本: str = ""
    OpenCL_C版本: str = ""
    扩展列表: str = ""
    计算单元数: int = 0
    最高频率: int = 0
    最大工作组: int = 0
    全局内存: int = 0
    本地内存: int = 0
    最大分配: int = 0
    共享内存: bool = False
    支持双精度: bool = False


def _query_bytes(handle, param: int, query) -> bytes:
    """先查长度再取内容，字符串类查询都走这里。"""
    size = ctypes.c_size_t(0)
    rt.F_检查(query(handle, param, 0, None, ctypes.byref(size)), "查询属性长度")
    buffer = ctypes.create_string_buffer(size.value)
    rt.F_检查(query(handle, param, size.value, buffer, ctypes.byref(size)), "查询属性内容")
    return buffer.raw[: size.value].rstrip(b"\x00")


def _query_string(handle, param: int, query) -> str:
    return _query_bytes(handle, param, query).decode("utf-8", errors="replace")


def _query_uint(handle, param: int, query) -> int:
    value = ctypes.c_uint32(0)
    rt.F_检查(query(handle, param, 4, ctypes.byref(value), None), "查询设备信息")
    return int(value.value)


def _query_ulong(handle, param: int, query) -> int:
    value = ctypes.c_uint64(0)
    rt.F_检查(query(handle, param, 8, ctypes.byref(value), None), "查询设备信息")
    return int(value.value)


def _query_size(handle, param: int, query) -> int:
    """size_t 类查询项，64 位下必须是八字节，用四字节读会被驱动判为参数非法。"""
    value = ctypes.c_size_t(0)
    rt.F_检查(query(handle, param, ctypes.sizeof(value), ctypes.byref(value), None), "查询设备信息")
    return int(value.value)


def _is_amd_platform(platform: int) -> bool:
    """判断平台是否属于 AMD：本项目只做 AMD 显卡加速，别家平台一律跳过。"""
    vendor = _query_string(platform, rt.CL_PLATFORM_VENDOR, rt.cl.clGetPlatformInfo)
    name = _query_string(platform, rt.CL_PLATFORM_NAME, rt.cl.clGetPlatformInfo)
    for text in (vendor, name):
        if "AMD" in text or "Advanced Micro Devices" in text:
            return True
    return False


class GpuBuffer:
    """显存缓冲区：出了作用域或被释放时自动回收，不允许重复释放。"""

    def __init__(self, mem: int, bytes_: int, owner: "GpuContext"):
        self._mem = mem
        self._bytes = bytes_
        self._owner = owner
        self._closed = False

    def F_句柄(self) -> int:
        """原生 cl_mem 句柄，只在需要调用底层函数时用。"""
        return self._mem

    def F_字节数(self) -> int:
        """分配时申请的容量，单位是字节。"""
        return self._bytes

    def F_释放(self) -> None:
        """释放显存，重复调用无副作用。"""
        if not self._closed and self._mem:
            rt.cl.clReleaseMemObject(self._mem)
            self._closed = True
            self._mem = 0

    def F_已释放(self) -> bool:
        """缓冲区是否已经释放。"""
        return self._closed

    def _require_open(self, what: str) -> None:
        if self._closed:
            raise ValueError(f"{what}：缓冲区已经释放，不能再使用。")

    def __enter__(self) -> "GpuBuffer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.F_释放()

    def __del__(self) -> None:
        try:
            self.F_释放()
        except Exception:
            pass

    def __repr__(self) -> str:
        state = "已释放" if self._closed else "有效"
        return f"GpuBuffer({F_格式化字节(self._bytes)}, {state})"


class GpuProgram:
    """编译后的程序，一个程序里可以有多个内核函数。"""

    def __init__(self, prog: int, owner: "GpuContext"):
        self._prog = prog
        self._owner = owner
        self._closed = False

    def F_句柄(self) -> int:
        """原生 cl_program 句柄。"""
        return self._prog

    def F_释放(self) -> None:
        """释放程序，重复调用无副作用。"""
        if not self._closed and self._prog:
            rt.cl.clReleaseProgram(self._prog)
            self._closed = True
            self._prog = 0

    def __enter__(self) -> "GpuProgram":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.F_释放()

    def __del__(self) -> None:
        try:
            self.F_释放()
        except Exception:
            pass


class GpuKernel:
    """内核对象，持有可启动的函数句柄。"""

    def __init__(self, kern: int, owner: "GpuContext"):
        self._kern = kern
        self._owner = owner
        self._closed = False

    def F_句柄(self) -> int:
        """原生 cl_kernel 句柄。"""
        return self._kern

    def F_参数个数(self) -> int:
        """内核声明的参数个数，用来在设参数时提前挡住越界。"""
        return _query_uint(self._kern, rt.CL_KERNEL_NUM_ARGS, rt.cl.clGetKernelInfo)

    def F_释放(self) -> None:
        """释放内核，重复调用无副作用。"""
        if not self._closed and self._kern:
            rt.cl.clReleaseKernel(self._kern)
            self._closed = True
            self._kern = 0

    def __enter__(self) -> "GpuKernel":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.F_释放()

    def __del__(self) -> None:
        try:
            self.F_释放()
        except Exception:
            pass


class GpuContext:
    """显卡计算上下文，一次 F_初始化 对应一块设备。"""

    def __init__(self) -> None:
        self._platform = 0
        self._device = 0
        self._context = 0
        self._queue = 0
        self._info = GpuInfo()
        self._ready = False

    # ---- 初始化与信息 ----

    def F_初始化(self, device_index: int = 0) -> "GpuContext":
        """初始化指定序号的设备，返回自身方便链式调用。"""
        rt.F_加载运行库()
        platforms = [item for item in self._enumerate_platforms() if _is_amd_platform(item)]
        if not platforms:
            raise RuntimeError("没有找到 AMD 的 OpenCL 平台，请确认显卡驱动正常。")
        devices: list[tuple[int, int]] = []
        for platform in platforms:
            for device in self._enumerate_devices(platform):
                devices.append((platform, device))
        if not devices:
            raise RuntimeError("AMD 平台上没有可用的显卡设备，请确认驱动正常。")
        if not 0 <= device_index < len(devices):
            names = "；".join(f"[{i}]" for i in range(len(devices)))
            raise IndexError(f"设备序号 {device_index} 越界，当前可用的 AMD 设备共 {len(devices)} 个。")
        self._platform, self._device = devices[device_index]

        err = ctypes.c_int32(0)
        device_list = (ctypes.c_void_p * 1)(ctypes.c_void_p(self._device))
        self._context = rt.cl.clCreateContext(None, 1, device_list, None, None, ctypes.byref(err))
        rt.F_检查(err.value, "clCreateContext")
        self._queue = rt.cl.clCreateCommandQueue(self._context, self._device, 0, ctypes.byref(err))
        rt.F_检查(err.value, "clCreateCommandQueue")
        self._info = self._collect_info(self._platform, self._device)
        self._ready = True
        return self

    @staticmethod
    def _enumerate_platforms() -> list[int]:
        count = ctypes.c_uint32(0)
        rt.F_检查(rt.cl.clGetPlatformIDs(0, None, ctypes.byref(count)), "clGetPlatformIDs")
        if count.value == 0:
            return []
        array = (ctypes.c_void_p * count.value)()
        rt.F_检查(rt.cl.clGetPlatformIDs(count.value, array, None), "clGetPlatformIDs")
        return [int(array[i]) for i in range(count.value)]

    @staticmethod
    def _enumerate_devices(platform: int) -> list[int]:
        count = ctypes.c_uint32(0)
        code = rt.cl.clGetDeviceIDs(platform, rt.CL_DEVICE_TYPE_GPU, 0, None, ctypes.byref(count))
        if code != rt.CL_SUCCESS or count.value == 0:
            return []
        array = (ctypes.c_void_p * count.value)()
        rt.F_检查(rt.cl.clGetDeviceIDs(platform, rt.CL_DEVICE_TYPE_GPU, count.value, array, None),
                  "clGetDeviceIDs")
        return [int(array[i]) for i in range(count.value)]

    @staticmethod
    def F_列出设备() -> list[tuple[str, str]]:
        """列出 AMD 平台下的显卡名称，方便多卡时挑序号。"""
        rt.F_加载运行库()
        result = []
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
        info.平台名 = _query_string(platform, rt.CL_PLATFORM_NAME, rt.cl.clGetPlatformInfo)
        info.平台厂商 = _query_string(platform, rt.CL_PLATFORM_VENDOR, rt.cl.clGetPlatformInfo)
        info.平台版本 = _query_string(platform, rt.CL_PLATFORM_VERSION, rt.cl.clGetPlatformInfo)
        info.设备名 = _query_string(device, rt.CL_DEVICE_NAME, rt.cl.clGetDeviceInfo)
        info.设备厂商 = _query_string(device, rt.CL_DEVICE_VENDOR, rt.cl.clGetDeviceInfo)
        info.设备版本 = _query_string(device, rt.CL_DEVICE_VERSION, rt.cl.clGetDeviceInfo)
        info.驱动版本 = _query_string(device, rt.CL_DEVICE_DRIVER_VERSION, rt.cl.clGetDeviceInfo)
        info.OpenCL_C版本 = _query_string(device, rt.CL_DEVICE_OPENCL_C_VERSION, rt.cl.clGetDeviceInfo)
        info.扩展列表 = _query_string(device, rt.CL_DEVICE_EXTENSIONS, rt.cl.clGetDeviceInfo)
        info.计算单元数 = _query_uint(device, rt.CL_DEVICE_MAX_COMPUTE_UNITS, rt.cl.clGetDeviceInfo)
        info.最高频率 = _query_uint(device, rt.CL_DEVICE_MAX_CLOCK_FREQUENCY, rt.cl.clGetDeviceInfo)
        info.最大工作组 = _query_size(device, rt.CL_DEVICE_MAX_WORK_GROUP_SIZE, rt.cl.clGetDeviceInfo)
        info.全局内存 = _query_ulong(device, rt.CL_DEVICE_GLOBAL_MEM_SIZE, rt.cl.clGetDeviceInfo)
        info.本地内存 = _query_ulong(device, rt.CL_DEVICE_LOCAL_MEM_SIZE, rt.cl.clGetDeviceInfo)
        info.最大分配 = _query_ulong(device, rt.CL_DEVICE_MAX_MEM_ALLOC_SIZE, rt.cl.clGetDeviceInfo)
        info.共享内存 = _query_uint(device, rt.CL_DEVICE_HOST_UNIFIED_MEMORY,
                                    rt.cl.clGetDeviceInfo) != 0
        info.支持双精度 = _query_ulong(device, rt.CL_DEVICE_DOUBLE_FP_CONFIG, rt.cl.clGetDeviceInfo) != 0
        return info

    def F_信息(self) -> GpuInfo:
        """设备信息快照，F_初始化 之前是空对象。"""
        return self._info

    # ---- 程序与内核 ----

    def F_编译(self, source: str, options: str = "") -> GpuProgram:
        """编译 OpenCL C 源码，失败时抛编译错误并带上驱动编译日志。"""
        raw = source.encode("utf-8")
        count = ctypes.c_uint32(1)
        strings = (ctypes.c_char_p * 1)(raw)
        lengths = (ctypes.c_size_t * 1)(len(raw))
        err = ctypes.c_int32(0)
        program = rt.cl.clCreateProgramWithSource(self._context, count.value, strings, lengths,
                                                  ctypes.byref(err))
        rt.F_检查(err.value, "clCreateProgramWithSource")
        devices = (ctypes.c_void_p * 1)(ctypes.c_void_p(self._device))
        code = rt.cl.clBuildProgram(program, 1, devices, options.encode("utf-8") or None, None, None)
        if code != rt.CL_SUCCESS:
            log = self._build_log(program)
            rt.cl.clReleaseProgram(program)
            raise rt.编译错误(code, "OpenCL 内核编译失败", log)
        return GpuProgram(program, self)

    def _build_log(self, program: int) -> str:
        """取驱动的编译日志，编译失败时最有价值的信息就在这里面。"""
        size = ctypes.c_size_t(0)
        code = rt.cl.clGetProgramBuildInfo(program, self._device, rt.CL_PROGRAM_BUILD_LOG, 0, None,
                                           ctypes.byref(size))
        if code != rt.CL_SUCCESS or size.value == 0:
            return "(驱动没有返回编译日志)"
        buffer = ctypes.create_string_buffer(size.value)
        rt.cl.clGetProgramBuildInfo(program, self._device, rt.CL_PROGRAM_BUILD_LOG, size.value, buffer,
                                    ctypes.byref(size))
        return buffer.raw[: size.value].rstrip(b"\x00").decode("utf-8", errors="replace")

    def F_取内核(self, program: GpuProgram, name: str) -> GpuKernel:
        """按函数名取出内核，名字写错时抛出带名字的异常。"""
        err = ctypes.c_int32(0)
        handle = rt.cl.clCreateKernel(program.F_句柄(), name.encode("utf-8"), ctypes.byref(err))
        if err.value != rt.CL_SUCCESS:
            raise rt.显卡错误(err.value, f"创建内核 {name}")
        return GpuKernel(handle, self)

    # ---- 显存与拷贝 ----

    def F_分配显存(self, size: int, flags: int = rt.CL_MEM_READ_WRITE) -> GpuBuffer:
        """分配显存，失败时抛异常；返回对象负责释放。"""
        err = ctypes.c_int32(0)
        mem = rt.cl.clCreateBuffer(self._context, flags, size, None, ctypes.byref(err))
        rt.F_检查(err.value, f"分配 {F_格式化字节(size)} 显存")
        return GpuBuffer(mem, size, self)

    def F_上传(self, buf: GpuBuffer, data, size: int | None = None) -> None:
        """阻塞式上传，接受 bytes、bytearray、memoryview 以及支持缓冲区协议的数组。"""
        buf._require_open("写入缓冲区")
        view = memoryview(data)
        if view.itemsize != 1:
            view = view.cast("B")
        raw = view.tobytes()
        if size is None:
            size = len(raw)
        if size > buf.F_字节数():
            raise ValueError(f"写入 {size} 字节超过缓冲区大小 {buf.F_字节数()} 字节。")
        rt.F_检查(rt.cl.clEnqueueWriteBuffer(self._queue, buf.F_句柄(), rt.CL_TRUE, 0, size,
                                             ctypes.c_char_p(raw), 0, None, None), "上传数据")

    def F_下载(self, buf: GpuBuffer, size: int | None = None) -> bytes:
        """阻塞式下载，返回字节串；不传长度时读满整个缓冲区。"""
        buf._require_open("读取缓冲区")
        if size is None:
            size = buf.F_字节数()
        if size > buf.F_字节数():
            raise ValueError(f"读取 {size} 字节超过缓冲区大小 {buf.F_字节数()} 字节。")
        out = ctypes.create_string_buffer(size)
        rt.F_检查(rt.cl.clEnqueueReadBuffer(self._queue, buf.F_句柄(), rt.CL_TRUE, 0, size, out, 0,
                                            None, None), "下载数据")
        return out.raw[:size]

    # ---- 参数与启动 ----

    def F_设置参数(self, kernel: GpuKernel, index: int, value) -> None:
        """设置内核参数：缓冲区、整数、浮点三种类型按 Python 类型自动选择编码。"""
        total = kernel.F_参数个数()
        if not 0 <= index < total:
            raise IndexError(f"参数序号 {index} 越界，该内核只声明了 {total} 个参数。")
        if isinstance(value, GpuBuffer):
            value._require_open("设置内核参数")
            payload = ctypes.c_void_p(value.F_句柄())
        elif isinstance(value, bool):
            raise TypeError("布尔值不直接映射到内核参数，请显式用 int 或 float。")
        elif isinstance(value, int):
            if 0 <= value < (1 << 32):
                payload = ctypes.c_uint32(value)
            elif -(1 << 31) <= value < 0:
                payload = ctypes.c_int32(value)
            else:
                raise OverflowError(f"整数 {value} 超出 32 位范围，内核参数只支持 32 位。")
        elif isinstance(value, float):
            payload = ctypes.c_float(value)
        else:
            raise TypeError(f"不支持的参数类型 {type(value).__name__}，只接受 GpuBuffer、int、float。")
        rt.F_检查(rt.cl.clSetKernelArg(kernel.F_句柄(), index, ctypes.sizeof(payload),
                                       ctypes.byref(payload)), f"设置参数 {index}")

    def F_设置本地内存(self, kernel: GpuKernel, index: int, size: int) -> None:
        """为 __local 参数指定字节数，驱动会按这个大小分配工作组私有内存。

        本地内存参数的传法是"只给大小、不给地址"，所以单独开一个入口，
        避免调用方误把大小当成一个整数参数传进去。
        """
        total = kernel.F_参数个数()
        if not 0 <= index < total:
            raise IndexError(f"参数序号 {index} 越界，该内核只声明了 {total} 个参数。")
        if size <= 0:
            raise ValueError("本地内存大小必须大于 0 字节。")
        rt.F_检查(rt.cl.clSetKernelArg(kernel.F_句柄(), index, size, None), f"设置本地内存参数 {index}")

    def F_启动(self, kernel: GpuKernel, global_size: int, local_size: int | None = None) -> None:
        """一维启动，global 自动向上取整到 local 的整数倍。"""
        if global_size <= 0:
            raise ValueError("global_size 必须大于 0。")
        if local_size is None:
            local_size = min(256, max(1, self._info.最大工作组))
        if local_size <= 0:
            raise ValueError("local_size 必须大于 0。")
        if self._info.最大工作组 and local_size > self._info.最大工作组:
            raise ValueError(f"local_size {local_size} 超过设备上限 {self._info.最大工作组}。")
        rounded = ((global_size + local_size - 1) // local_size) * local_size
        global_ptr = (ctypes.c_size_t * 1)(rounded)
        local_ptr = (ctypes.c_size_t * 1)(local_size)
        rt.F_检查(rt.cl.clEnqueueNDRangeKernel(self._queue, kernel.F_句柄(), 1, None, global_ptr,
                                               local_ptr, 0, None, None), "启动内核")

    def F_启动二维(self, kernel: GpuKernel, gx: int, gy: int, lx: int, ly: int) -> None:
        """二维启动，两个维度都必须能被对应的 local 整除，接口会先检查。"""
        if gx <= 0 or gy <= 0 or lx <= 0 or ly <= 0:
            raise ValueError("二维启动的尺寸都必须大于 0。")
        if gx % lx != 0 or gy % ly != 0:
            raise ValueError(f"global ({gx}, {gy}) 必须是 local ({lx}, {ly}) 的整数倍。")
        if self._info.最大工作组 and lx * ly > self._info.最大工作组:
            raise ValueError(f"工作组大小 {lx * ly} 超过设备上限 {self._info.最大工作组}。")
        offsets = (ctypes.c_size_t * 2)(0, 0)
        globals_ = (ctypes.c_size_t * 2)(gx, gy)
        locals_ = (ctypes.c_size_t * 2)(lx, ly)
        rt.F_检查(rt.cl.clEnqueueNDRangeKernel(self._queue, kernel.F_句柄(), 2, offsets, globals_,
                                               locals_, 0, None, None), "启动二维内核")

    def F_工作组上限(self, kernel: GpuKernel) -> int:
        """查该内核在本设备的本地工作组上限。"""
        value = ctypes.c_size_t(0)
        rt.F_检查(rt.cl.clGetKernelWorkGroupInfo(kernel.F_句柄(), self._device,
                                                 rt.CL_KERNEL_WORK_GROUP_SIZE,
                                                 ctypes.sizeof(value), ctypes.byref(value),
                                                 None), "查询工作组上限")
        return int(value.value)

    def F_同步(self) -> None:
        """等待队列里已入队的任务全部完成。"""
        rt.F_检查(rt.cl.clFinish(self._queue), "clFinish")

    # ---- 原生句柄与生命周期 ----

    def F_队列(self) -> int:
        """原生 cl_command_queue 句柄。"""
        return self._queue

    def F_设备(self) -> int:
        """原生 cl_device_id 句柄。"""
        return self._device

    def F_上下文(self) -> int:
        """原生 cl_context 句柄。"""
        return self._context

    def F_释放(self) -> None:
        """释放队列与上下文，重复调用无副作用。"""
        if self._queue:
            rt.cl.clReleaseCommandQueue(self._queue)
            self._queue = 0
        if self._context:
            rt.cl.clReleaseContext(self._context)
            self._context = 0
        self._ready = False

    def __enter__(self) -> "GpuContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.F_释放()

    def __del__(self) -> None:
        try:
            self.F_释放()
        except Exception:
            pass

    def __repr__(self) -> str:
        if not self._ready:
            return "GpuContext(未初始化)"
        return f"GpuContext({self._info.设备名}, {self._info.计算单元数} CUs)"
