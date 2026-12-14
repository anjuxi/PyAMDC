# PyAMDC

Python bindings for the AMDC accelerator layer: call the AMD GPU from plain Python through `ctypes`, with no `pyopencl`, no numpy, and no vendor SDK.

`PyAMDC` mirrors the C++ API one-to-one — same object model, same call sequence, same kernel sources — so a program can move between the two without relearning anything.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![OpenCL](https://img.shields.io/badge/OpenCL-2.1-orange)
![平台](https://img.shields.io/badge/%E5%B9%B3%E5%8F%B0-Windows%2010%2F11-lightgrey)
![依赖](https://img.shields.io/badge/%E4%B8%89%E6%96%B9%E4%BE%9D%E8%B5%96-%E6%97%A0-green)

## What it does

- Loads `OpenCL.dll` at runtime and binds the 24 functions it needs. Missing ICD entries fall back to `C:\Windows\System32\amdocl64.dll`.
- Enumerates AMD OpenCL platforms and their GPU devices only, then wraps contexts, command queues, programs, kernels and buffers in objects with deterministic cleanup.
- Ships eight kernel families as embedded source: SAXPY, vector add, tiled GEMM, two-stage reduce, dot product, transcendental map, Monte Carlo π, 2D heat step.
- Validates what a library can validate — kernel argument count, buffer bounds, work-group size, launch divisibility — and raises typed exceptions for everything else.
- Times work the way the GPU expects: prewarm, enqueue continuously, synchronize once.

## Requirements

| Item | Requirement |
|---|---|
| OS | Windows 10/11, 64-bit |
| Python | 3.9 or newer, 64-bit |
| GPU | AMD graphics card with the OpenCL runtime shipped in the driver |
| Third-party packages | none |

## Project layout

```
PyAMDC/
├── pyamdc/
│   ├── __init__.py     public exports
│   ├── runtime.py      library loading, prototypes, error codes, exceptions
│   ├── gpu.py          GpuContext + GpuBuffer / GpuProgram / GpuKernel / GpuInfo
│   └── kernels.py      embedded OpenCL C sources
├── PyAMDC_tutorial.md  full walkthrough
├── readme.md           English documentation (this file)
└── readme_CN.md        Chinese documentation
```

[PyAMDC_tutorial.md](PyAMDC_tutorial.md) is the full walkthrough — quick start, complete API reference with examples, kernel conventions, timing, error diagnosis, and the C++-to-Python mapping table.

## Installation

```powershell
pip install pyamdc
```

Requires Windows 10/11 64-bit, Python 3.9 or newer, and an AMD driver that ships the OpenCL runtime. No third-party packages are pulled in.

## Quick start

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

Save it as `saxpy_demo.py` and run it:

```powershell
python saxpy_demo.py
```

## API

### GpuContext

| Call | Meaning |
|---|---|
| `GpuContext().F_初始化(device_index=0)` | Enumerate AMD platforms, create context and queue, cache device info; returns self |
| `gpu.F_信息()` | `GpuInfo` dataclass: `设备名`, `计算单元数`, `全局内存`, `最大工作组`, `共享内存`, `支持双精度`, … |
| `GpuContext.F_列出设备()` | `[(platform, device), …]` over AMD GPUs only, for multi-GPU selection |
| `gpu.F_编译(source, options="")` | Compile OpenCL C; raises `编译错误` with the driver log on failure |
| `gpu.F_取内核(program, name)` | Fetch a kernel; the name appears in the error if it does not exist |
| `gpu.F_分配显存(size, flags=CL_MEM_READ_WRITE)` | Allocate device memory |
| `gpu.F_上传(buf, data, size=None)` | Blocking upload from `bytes` / `bytearray` / `memoryview` |
| `gpu.F_下载(buf, size=None)` | Blocking download, returns `bytes` |
| `gpu.F_设置参数(kernel, index, value)` | `GpuBuffer` → `cl_mem`, `int` → 32-bit, `float` → `c_float` |
| `gpu.F_设置本地内存(kernel, index, size)` | Declare the byte size of a `__local` parameter |
| `gpu.F_启动(kernel, global, local=None)` | 1D launch, global rounded up to a multiple of local |
| `gpu.F_启动二维(kernel, gx, gy, lx, ly)` | 2D launch, both dimensions must be divisible |
| `gpu.F_工作组上限(kernel)` | Per-kernel work-group cap |
| `gpu.F_同步()` | Wait for everything enqueued so far |
| `gpu.F_队列()` / `gpu.F_设备()` / `gpu.F_上下文()` | Raw handles for calls the wrapper does not cover |

### Resources and helpers

| Name | Meaning |
|---|---|
| `GpuBuffer` | `F_句柄()`, `F_字节数()`, `F_释放()`, context manager; frees on scope exit |
| `GpuProgram` / `GpuKernel` | RAII wrappers; `GpuKernel.F_参数个数()` is queried for argument checks |
| `F_格式化字节(value)` / `F_格式化数量(value)` | `"6.22 GB"`, `"16,777,216"` |
| `显卡错误` | Carries `code` and the failing call; message is in Chinese |
| `编译错误` | Adds `.log` with the driver compiler output |
| `F_加载运行库(preferred=None)` | Explicit load, if you want to fail early |
| `BASIC_KERNELS` | Embedded source of all kernel families |

## Measured performance

Ryzen 7 6800H, Radeon 680M (gfx1035, 6 CUs, 6.22 GB shared), driver 3652.0, Python 3.11 64-bit, measured with the kernels in `kernels.py`:

| Kernel | Size | Time | Throughput |
|---|---|---|---|
| SAXPY (float4) | 16M floats | 3.1–3.6 ms | 56–65 GB/s |
| Vector add (float4) | 16M floats | 3.1 ms | 65 GB/s |
| Reduce (two-stage) | 16M floats | 1.6 ms | 41 GB/s |
| Dot product | 16M floats | 2.2 ms | 60 GB/s |
| Transcendental map | 8M floats | 1.8 ms | 4.7 G element/s |
| GEMM (16×16 tiled) | 512³ | 0.9 ms | 306 GFLOPS |
| Monte Carlo π | 67M samples | 0.8 ms | 82.9 G sample/s |

The integrated GPU shares memory bandwidth with the CPU, so memory-bound kernels gain a few times over single-threaded Python-side code, not an order of magnitude. Compute-heavy work — transcendental functions and GEMM — shows the real gap.

## Design notes

The library is meant to be used as a product: callers see only Python objects, never `ctypes` details or raw handles unless they ask for them.

**What the interface protects against**

- Leaked GPU objects — buffers, programs, kernels and contexts all free themselves, and repeated `F_释放()` is harmless.
- Using a released buffer — every operation checks the closed flag and raises `ValueError`.
- Mismatched argument index — `F_设置参数` queries `CL_KERNEL_NUM_ARGS` and raises `IndexError` before the driver sees a bad index.
- Oversized transfers — `F_上传` / `F_下载` refuse to move more bytes than the buffer holds.
- Silent launch defects — `F_启动` rounds the global size up, `F_启动二维` verifies divisibility, and both check the device work-group cap.
- Lost compile errors — build failures raise `编译错误` carrying the driver log, not a bare error code.

**What stays the caller's responsibility**

- Kernel signature: argument order and types must match the OpenCL C declaration.
- Synchronization: nothing blocks until `F_同步()` or `F_下载()`.
- Thread safety: one `GpuContext` owns one queue; use one context per thread.
- Buffer lifetime: keep buffers alive until the work using them has finished.

**Escape hatches keep it flexible**

`gpu.F_队列()`, `gpu.F_设备()` and `gpu.F_上下文()` hand back native handles, `pyamdc.runtime.cl` exposes the full function table, and `F_编译()` forwards compile options straight to the driver. Nothing in the wrapper prevents mixing hand-written OpenCL calls with the wrapper's objects.

## Differences from the C++ AMDC

- Strictness moved into the interface: argument count, buffer bounds and 2D divisibility are checked in Python, where the C++ layer leaves them to the caller.
- `F_设置本地内存` exists because dynamic local memory needs "size without address", which does not fit a generic `F_设置参数`.
- Errors raise exceptions instead of terminating the process, so a Python host can recover or retry.
- Timing lives in the caller's code, not the library — the library never decides when to synchronize.

## Limitations

- One command queue per context; no multi-stream overlap or event-based dependencies.
- No zero-copy numpy integration: data crosses the boundary as `bytes`, so conversions cost a copy.
- Kernels compile at runtime on every process start; there is no offline binary cache.
- Single precision path only.

## Contact

谙弆悕博士（Ailan Anjuxi）

📫 邮箱：anjuxi.ME@outlook.com

📞 SIP 电话：sip:anjuxi@sip.linphone.org

> © 2026 谙弆悕博士（Ailan Anjuxi），All rights reserved.
