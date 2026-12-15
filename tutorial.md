# PyAMDC 教程

PyAMDC 是 AMDC 加速层的 Python 版本：只靠标准库，就能把 OpenCL 内核交给本机 AMD 显卡执行。它不是深度学习框架，也不替代 numpy——没有张量、自动微分或多队列调度。

依赖只有驱动自带的 OpenCL 运行库。库会依次尝试 `OpenCL.dll` 和 `amdocl64.dll`；枚举时只收 AMD 平台，所以 `init` 的序号只对应 AMD 显卡。

## 1. 最小可运行程序

从工作区运行时，`PyAMDAI` 会先把 `PyAMDC/` 注入 `sys.path`；单独跑本包时在其父目录启动即可。

```python
from array import array
from pyamdc import BASIC_KERNELS, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE, GpuContext

n = 1 << 16
with GpuContext().init(0) as gpu:
    info = gpu.info()
    print(f"{info.device_name} | {info.compute_units} compute units")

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

两个容易忽略的细节：`upload` 接受 `bytes` 类对象，传 `array("f", …)` 也可以；`download` 返回 `bytes`，用 `array.frombytes` 还原，别逐元素解包。

## 2. 对象生命周期

`GpuContext().init(index)` 枚举设备、建上下文和队列，缓存设备信息后返回自身。`with` 退出时释放；`release()` 可重复调用。`GpuBuffer`、`GpuProgram`、`GpuKernel` 同样出作用域自动释放，关闭后再访问会抛 `ReleasedError`，不会把野指针交给驱动。

`queue()`、`device()`、`context()` 返回原生句柄，`pyamdc.runtime.cl` 暴露整张函数表，`build(options=...)` 把编译选项原样透传驱动。这三条口子让未封装的 OpenCL 调用仍可混用。

## 3. 接口速查

### 运行时

| 名字 | 说明 |
|---|---|
| `load_runtime(preferred=None)` | 加载动态库并绑定函数表；失败抛 `RuntimeError` |
| `error_text(code)` | 错误码转英文原因，如 `error_text(-51)` → `"argument size mismatch"` |
| `check(code, what)` | 非零抛 `GpuError`，可指定异常类型 |
| `runtime.cl` | 已绑定的原生函数表 |
| `BASIC_KERNELS` | 内嵌的基础内核源码（11 个内核） |
| `AI_KERNELS` | 内嵌的数学内核源码（36 个内核，供上层框架调用） |

### GpuContext

| 方法 | 说明 |
|---|---|
| `init(device_index=0)` / `list_devices()` | 初始化 / 列出 AMD 设备 |
| `info()` | `GpuInfo` 快照，字段有 `device_name`、`compute_units`、`global_memory`、`max_work_group`、`unified_memory`、`fp64` 等 |
| `build(source, options="")` / `get_kernel(program, name)` | 编译与取内核 |
| `alloc_buffer(size, flags=...)` | 分配显存，返回 `GpuBuffer` |
| `upload(buf, data, size=None, offset=0)` | 阻塞上传，接受 `bytes` / `bytearray` / `memoryview` / `array` |
| `download(buf, size=None, offset=0)` | 阻塞下载，返回 `bytes` |
| `copy_buffer(src, dst, nbytes, src_offset=0, dst_offset=0)` | 设备内拷贝 |
| `fill_buffer(buf, pattern, nbytes=None, offset=0)` | 四字节模式填充 |
| `set_arg(k, i, value)` / `set_local_arg(k, i, size)` / `set_arg_wide(k, i, value, kind)` | 内核参数；`kind` 取 `int64` / `uint64` / `double` |
| `launch(k, global, local=None)` / `launch_2d(...)` / `launch_3d(...)` | 一维、二维、三维启动 |
| `work_group_limit(k)` / `synchronize()` / `time_it(callable, *args, **kwargs)` | 上限、等待、计时 |
| `queue()` / `device()` / `context()` | 原生句柄 |

`GpuBuffer` 提供 `handle()`、`nbytes()`、`is_released()`、`release()`；`GpuKernel` 另有 `arg_count()`。`format_bytes(value)` 和 `format_count(value)` 做容量与千位分隔格式化。

### 异常

`GpuError` 带 `code` 和出错调用点；`BuildError` 另有 `.log`；`ArgumentError`、`ReleasedError`、`DeviceUnavailableError` 同时是 `ValueError`（初始化失败除外）。参数索引越界抛 `IndexError`，`bool` 参数抛 `TypeError`，超过 32 位的整数抛 `OverflowError`。

## 4. 写内核的约定

内核以字符串内嵌，运行时由驱动编译，改算法不用重装任何东西。

1. 每个工作项负责一个输出元素，开头写边界判断 `if (i < n)`；`launch` 会把 global 向上取整，多出来的工作项自己退出。
2. 一维内核本地工作组用 256，二维用 16×16。
3. 规模一律通过参数传，不写死在源码里。
4. 想向量化就把指针换成 `float4`，规模除以四。

```c
__kernel void saxpy(__global const float* x, __global float* y,
                    const float a, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}
```

## 5. 计时与校验

核显会降频，先预热再连续入队，末尾只同步一次：

```python
for _ in range(3):
    gpu.launch(kernel, n, 256)
gpu.synchronize()

start = time.perf_counter()
for _ in range(10):
    gpu.launch(kernel, n, 256)
gpu.synchronize()
ms = (time.perf_counter() - start) * 1000.0 / 10
```

`time_it()` 把这套流程封装成一次调用，且不吞异常。SAXPY 这类原地累加内核重复运行后要把初值写回去再校验。

结果比较用 `array` 切片，不要写 Python 循环：逐元素运算容差可取 `1e-5` 到 `1e-4`；矩阵乘改按量级比较绝对误差 `max_abs_diff <= 2e-4 * max_abs_ref`，避免正负抵消处误报；出现 `nan` 或 `inf` 一律失败。

## 6. 出错时看哪里

| 现象 | 原因 |
|---|---|
| `RuntimeError` 加载运行库失败 | 驱动未装或显卡不是 AMD |
| `RuntimeError` 找不到 AMD 平台 | 运行库可加载但枚举不到 AMD 设备 |
| `IndexError` 设备序号越界 | 没有可用显卡或序号超过 AMD 设备数 |
| `GpuError` 错误码 -30 / -51 | 参数取值或大小不对 |
| `BuildError` | 内核语法错，读 `.log` 里的行号 |
| `ValueError` 工作组超限 / 不整除 | 调小 `local`，或把 global 补到整除 |
| 结果全零 | 忘了 `synchronize`，或内核提前返回 |
| 结果部分错 | 边界判断错，或参数顺序与内核签名不一致 |

## 7. 边界

单命令队列、无事件依赖；数据以 `bytes` 过边界，没有 numpy 零拷贝；内核每次进程启动重新编译；只有单精度路径。需要更多能力时，优先让内核多做几步，而不是反复 `download` 回主机。
