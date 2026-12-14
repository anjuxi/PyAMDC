# PyAMDC

AMDC 加速层的 Python 版本：用标准库 `ctypes` 直接绑定 OpenCL，调用本机 AMD 显卡做计算。不需要 `pyopencl`，不需要 numpy，也不需要安装显卡 SDK。

接口与 C++ 版一一对应：同样的对象模型、同样的调用顺序、同样的内核源码。同一套算法可以在两种语言之间平移，不用重新学一遍。

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![OpenCL](https://img.shields.io/badge/OpenCL-2.1-orange)
![平台](https://img.shields.io/badge/%E5%B9%B3%E5%8F%B0-Windows%2010%2F11-lightgrey)
![依赖](https://img.shields.io/badge/%E4%B8%89%E6%96%B9%E4%BE%9D%E8%B5%96-%E6%97%A0-green)

## 能做什么

- 运行时加载 `OpenCL.dll` 并绑定需要的 24 个函数；系统里 ICD 注册项缺失时自动回退到 `C:\Windows\System32\amdocl64.dll`。
- 只枚举 AMD 平台上的 GPU 设备，再把上下文、命令队列、程序、内核、缓冲区包装成对象，出了作用域自动释放。
- 自带八类内核源码：SAXPY、向量加法、分块矩阵乘、两级归约、点积、超越函数、蒙特卡洛圆周率、二维热传导。
- 把接口层能挡的错误全挡掉：参数个数、缓冲区越界、工作组上限、二维启动整除性。
- 计时方式按显卡的脾气来：预热、连续入队、末尾只同步一次。

## 依赖说明

| 项目 | 要求 |
|---|---|
| 操作系统 | Windows 10/11 64 位 |
| Python | 3.9 及以上，64 位 |
| 显卡 | 驱动自带 OpenCL 运行时的 AMD 显卡（本机实测 Radeon 680M，gfx1035） |
| 第三方包 | 无 |

## 项目结构

```
PyAMDC/
├── pyamdc/
│   ├── __init__.py     对外导出的名字
│   ├── runtime.py      动态库加载、函数原型、错误码、异常类型
│   ├── gpu.py          GpuContext 与 GpuBuffer / GpuProgram / GpuKernel / GpuInfo
│   └── kernels.py      内嵌的 OpenCL C 内核源码
├── PyAMDC_tutorial.md  完整教程
├── readme.md           英文文档（主文档）
└── readme_CN.md        中文文档（本文件）
```

完整教程见 [PyAMDC_tutorial.md](PyAMDC_tutorial.md)：快速上手、全部对外接口的说明与示例、内核约定、计时方法、出错排查，以及 C++ 接口到 Python 的对照表。

## 安装

```powershell
pip install pyamdc
```

要求 Windows 10/11 64 位、Python 3.9 及以上，显卡驱动自带 OpenCL 运行时。不拉取任何第三方包。

## 快速开始

```python
from array import array
from pyamdc import BASIC_KERNELS, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE, GpuContext

n = 1 << 16
with GpuContext().F_初始化(0) as gpu:
    program = gpu.F_编译(BASIC_KERNELS)
    kernel = gpu.F_取内核(program, "saxpy")

    dev_x = gpu.F_分配显存(n * 4, CL_MEM_READ_ONLY)
    dev_y = gpu.F_分配显存(n * 4, CL_MEM_READ_WRITE)
    gpu.F_上传(dev_x, array("f", [1.0]) * n)
    gpu.F_上传(dev_y, array("f", [2.0]) * n)

    gpu.F_设置参数(kernel, 0, dev_x)
    gpu.F_设置参数(kernel, 1, dev_y)
    gpu.F_设置参数(kernel, 2, 2.5)
    gpu.F_设置参数(kernel, 3, n)
    gpu.F_启动(kernel, n, 256)
    gpu.F_同步()

    result = array("f")
    result.frombytes(gpu.F_下载(dev_y))
    print(result[0])  # 4.5
```

保存为 `saxpy_demo.py` 运行：

```powershell
python saxpy_demo.py
```

## 接口说明

### GpuContext

| 调用 | 含义 |
|---|---|
| `GpuContext().F_初始化(device_index=0)` | 枚举 AMD 平台、建上下文与队列、缓存设备信息，返回自身 |
| `gpu.F_信息()` | `GpuInfo`：`设备名`、`计算单元数`、`全局内存`、`最大工作组`、`共享内存`、`支持双精度` 等 |
| `GpuContext.F_列出设备()` | 只列出 AMD 显卡的 `[(平台, 设备), …]`，多卡时用来挑序号 |
| `gpu.F_编译(source, options="")` | 编译 OpenCL C 源码，失败抛 `编译错误` 并带上驱动日志 |
| `gpu.F_取内核(program, name)` | 取内核，名字写错时异常里带名字 |
| `gpu.F_分配显存(size, flags=CL_MEM_READ_WRITE)` | 分配显存 |
| `gpu.F_上传(buf, data, size=None)` | 阻塞上传，数据可以是 `bytes`、`bytearray`、`memoryview` |
| `gpu.F_下载(buf, size=None)` | 阻塞下载，返回 `bytes` |
| `gpu.F_设置参数(kernel, index, value)` | 缓冲区、整数、浮点按 Python 类型自动选编码 |
| `gpu.F_设置本地内存(kernel, index, size)` | 给 `__local` 参数声明字节数 |
| `gpu.F_启动(kernel, global, local=None)` | 一维启动，global 自动向上取整 |
| `gpu.F_启动二维(kernel, gx, gy, lx, ly)` | 二维启动，两个维度都必须整除 |
| `gpu.F_工作组上限(kernel)` | 该内核的本地工作组上限 |
| `gpu.F_同步()` | 等待已入队任务全部完成 |
| `gpu.F_队列()` / `gpu.F_设备()` / `gpu.F_上下文()` | 原生句柄，封装没覆盖的调用用得上 |

### 资源与辅助

| 名字 | 含义 |
|---|---|
| `GpuBuffer` | `F_句柄()`、`F_字节数()`、`F_释放()`，支持 `with`，出作用域自动释放 |
| `GpuProgram` / `GpuKernel` | 同样是自动释放的句柄；`GpuKernel.F_参数个数()` 用于参数检查 |
| `F_格式化字节(value)` / `F_格式化数量(value)` | `"6.22 GB"`、`"16,777,216"` |
| `显卡错误` | 带 `code` 与出错调用点的异常 |
| `编译错误` | 额外带 `.log`，内容是驱动编译器输出 |
| `F_加载运行库(preferred=None)` | 手动提前加载，想让环境问题早失败时用 |
| `BASIC_KERNELS` | 全部内核源码字符串 |

## 本机实测

测试平台：Ryzen 7 6800H，Radeon 680M（gfx1035，6 个计算单元，6.22 GB 共享内存），驱动 3652.0，Python 3.11 64 位，用 `kernels.py` 里的内核实测。

| 内核 | 规模 | 耗时 | 吞吐 |
|---|---|---|---|
| SAXPY（float4） | 16M 单精度 | 3.1–3.6 ms | 56–65 GB/s |
| 向量加法（float4） | 16M 单精度 | 3.1 ms | 65 GB/s |
| 两级归约 | 16M 单精度 | 1.6 ms | 41 GB/s |
| 点积 | 16M 单精度 | 2.2 ms | 60 GB/s |
| 超越函数 | 8M 单精度 | 1.8 ms | 47 亿个/秒 |
| 矩阵乘（16×16 分块） | 512³ | 0.9 ms | 306 GFLOPS |
| 蒙特卡洛 π | 6700 万样本 | 0.8 ms | 829 亿样本/秒 |

核显与 CPU 共用内存带宽，所以纯访存型内核只比单线程代码快几倍，不会是数量级的差距；真正拉开差距的是超越函数和矩阵乘这类计算密集型任务。

## 设计说明

这个库按"产品"来设计：调用方只面对 Python 对象，除非主动索取，否则拿不到任何 `ctypes` 细节。

**接口替你挡住的事**

- 资源泄漏：缓冲区、程序、内核、上下文都会自己释放，重复 `F_释放()` 没有副作用。
- 用已释放的缓冲区：所有操作检查关闭标记，直接抛 `ValueError`。
- 参数序号写错：`F_设置参数` 先查 `CL_KERNEL_NUM_ARGS`，越界在进入驱动前就抛 `IndexError`。
- 传输越界：`F_上传` / `F_下载` 拒绝移动超过缓冲区容量的字节数。
- 启动尺寸不对：`F_启动` 自动取整，`F_启动二维` 检查整除，两者都检查工作组上限。
- 编译错误被吞：失败抛 `编译错误`，异常里带驱动完整日志。

**仍然由调用方负责的事**

- 内核签名一致性：参数顺序、类型必须和 OpenCL C 声明一致。
- 同步时机：`F_同步()` 或 `F_下载()` 之前，没有任何操作会阻塞等待。
- 线程安全：一个上下文对应一个命令队列，多线程请各用各的上下文。
- 缓冲区生命周期：用它的任务完成前，别让它被回收。

**保留灵活性的三个口子**

`gpu.F_队列()`、`gpu.F_设备()`、`gpu.F_上下文()` 交出原生句柄，`pyamdc.runtime.cl` 暴露整张函数表，`F_编译()` 的编译选项直接透传驱动。想混着手写 OpenCL 调用，包装层不会拦你。

## 与 C++ 版的差异

- 严格性往接口里挪了一步：参数个数、缓冲区边界、二维整除性在 Python 版检查，C++ 版把这些留给调用方。
- 增加了 `F_设置本地内存`：动态本地内存的传法是"只给大小不给地址"，塞进通用 `F_设置参数` 会变成传错值。
- 错误抛异常而不是终止进程，宿主机可以捕获、重试或降级。
- 计时逻辑留给调用方，库本身不替你决定何时同步。

## 当前边界

- 每个上下文只有一条命令队列，没有多流并发与事件依赖。
- 没有 numpy 零拷贝：数据以 `bytes` 过边界，转换要多拷一次。
- 内核每次进程启动都重新编译，没有二进制缓存。
- 只做单精度路径。

## 联系作者

谙弆悕博士（Ailan Anjuxi）

📫 邮箱：anjuxi.ME@outlook.com

📞 SIP 电话：sip:anjuxi@sip.linphone.org

> © 2026 谙弆悕博士（Ailan Anjuxi），All rights reserved.
