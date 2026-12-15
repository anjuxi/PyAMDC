# PyAMDC

AMDC 加速层的 Python 版本。用标准库 `ctypes` 直接绑定 OpenCL，不依赖 `pyopencl`、numpy 或显卡 SDK。

PyAMDC 是底层，完整的训练框架在同级的 `PyAMDAI`，那边会按相对位置找到本目录。

## 要求

- Windows 10/11 64 位
- Python 3.9 及以上，64 位
- 驱动自带 OpenCL 运行时的 AMD 显卡
- 无第三方包

## 结构

```text
PyAMDC/
├── pyamdc/
│   ├── __init__.py     对外导出的名字
│   ├── runtime.py      动态库加载、错误码与异常
│   ├── gpu.py          GpuContext 和资源包装
│   └── kernels.py      内嵌的 OpenCL C 内核源码
├── tutorial.md         简明教程
└── readme*.md          说明文档
```

工作区里 `PyAMDAI` 会在导入前向 `sys.path` 注入 `PyAMDC/`，所以这条调用链不需要安装步骤。单独使用本包时仍可 `pip install pyamdc`。

## 最小示例

```python
from array import array
from pyamdc import BASIC_KERNELS, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE, GpuContext

n = 1 << 16
with GpuContext().init(0) as gpu:
    program = gpu.build(BASIC_KERNELS)
    kernel = gpu.get_kernel(program, "saxpy")

    dev_x = gpu.alloc_buffer(n * 4, CL_MEM_READ_ONLY)
    dev_y = gpu.alloc_buffer(n * 4, CL_MEM_READ_WRITE)
    gpu.upload(dev_x, array("f", [1.0]) * n)
    gpu.upload(dev_y, array("f", [2.0]) * n)

    for index, value in enumerate((dev_x, dev_y, 2.5, n)):
        gpu.set_arg(kernel, index, value)
    gpu.launch(kernel, n, 256)
    gpu.synchronize()

    result = array("f")
    result.frombytes(gpu.download(dev_y))
    print(result[0])  # 4.5
```

## 接口概览

| 调用 | 作用 |
|---|---|
| `GpuContext().init(device_index=0)` | 枚举 AMD 显卡、建上下文与队列，返回自身 |
| `gpu.info()` | `GpuInfo`：设备名、计算单元、显存、上限、fp64、扩展 |
| `GpuContext.list_devices()` | 只列 AMD 显卡的 `[(平台, 设备), …]` |
| `gpu.build(source, options="")` | 编译 OpenCL C，失败抛 `BuildError` 并带驱动日志 |
| `gpu.get_kernel(program, name)` | 按名字取内核 |
| `gpu.alloc_buffer(size, flags=CL_MEM_READ_WRITE)` | 分配显存 |
| `gpu.upload` / `gpu.download` | 阻塞传输，可指定 `size` 与 `offset` |
| `gpu.copy_buffer` / `gpu.fill_buffer` | 设备内拷贝与四字节模式填充 |
| `gpu.set_arg` / `set_local_arg` / `set_arg_wide` | 内核参数、local 大小、64 位整数或双精度 |
| `gpu.launch` / `launch_2d` / `launch_3d` | 一维、二维、三维启动，带整除校验 |
| `gpu.work_group_limit` / `synchronize` / `time_it` | 上限、等待、计时启动 |
| `gpu.queue()` / `device()` / `context()` | 原生句柄，给未封装的调用使用 |

`GpuBuffer`、`GpuProgram`、`GpuKernel` 出作用域或退出 `with` 时自动释放，重复 `release()` 无副作用。异常统一为 `GpuError` 及其子类 `BuildError`、`ArgumentError`、`ReleasedError`、`DeviceUnavailableError`；`error_text(code)` 给出英文原因。

## 当前边界

每个上下文一条命令队列，没有事件依赖；没有 numpy 零拷贝；内核每次进程启动都重新编译；只做单精度。内核约定、计时和排错见 [tutorial.md](tutorial.md)。

## 许可证

见 [LICENSE](LICENSE)。
