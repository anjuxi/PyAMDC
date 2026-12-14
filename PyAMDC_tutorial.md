# PyAMDC 教程

PyAMDC 是 AMDC 加速层的 Python 版本：不装 `pyopencl`、不装 numpy、不装显卡 SDK，用标准库就能把计算交给 AMD 显卡。

读完这份教程，你能做到：

- 在自己的脚本里初始化显卡、分配显存、上传数据、启动内核、读回结果。
- 照着一一对应的接口表，把 C++ 版的 AMDC 代码平移到 Python。
- 知道接口替你挡了哪些错、还有哪些责任在自己身上。
- 测出可信的吞吐，而不是被低频状态骗到的一半数字。

文中所有示例都来自项目里实际跑通的代码，可直接复制运行。

---

## 一、它是什么，不是什么

**是**：一层薄而完整的 OpenCL 运行时封装。加载动态库、建上下文与队列、编译内核、管显存、设参数、启动、同步，全部包装成 Python 对象。

**不是**：深度学习框架、numpy 替代品、自动调优器。没有张量、没有自动微分、没有算子融合，也没有多队列调度。

| 你想要的 | 用什么 |
|---|---|
| 在 Python 里直接调 AMD 显卡 | PyAMDC（本教程） |
| C++ 里做同样的事 | 同级目录的 AMDC，接口一一对应 |
| 别家显卡的 OpenCL | 不支持，设备列表只收 AMD 平台 |

依赖只有一个：显卡驱动自带的 OpenCL 运行库。库会依次尝试 `OpenCL.dll` 和 `C:\Windows\System32\amdocl64.dll`，任一个能用就行。同一台机器上如果还装了 Intel 或 NVIDIA 的 OpenCL 运行时，它们的平台会被跳过，`F_初始化` 的序号只对应 AMD 显卡。

---

## 二、最小可运行程序

把 `PyAMDC` 目录放进 `sys.path`（或在其父目录运行），然后：

```python
# saxpy 示例：y = a * x + y，演示 PyAMDC 的完整生命周期。
from array import array

from pyamdc import BASIC_KERNELS, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE, GpuContext

n = 1 << 16
with GpuContext().F_初始化(0) as gpu:
    # 一、看设备。F_信息 返回初始化时缓存的快照，重复读不会反复查询驱动。
    info = gpu.F_信息()
    print(f"{info.设备名} | {info.计算单元数} 个计算单元")

    # 二、编译内核源码并取出函数。八类基础内核都在 BASIC_KERNELS 里。
    program = gpu.F_编译(BASIC_KERNELS)
    kernel = gpu.F_取内核(program, "saxpy")

    # 三、分配显存并上传数据。缓冲区出了 with 块自动释放。
    dev_x = gpu.F_分配显存(n * 4, CL_MEM_READ_ONLY)
    dev_y = gpu.F_分配显存(n * 4, CL_MEM_READ_WRITE)
    gpu.F_上传(dev_x, array("f", [1.0]) * n)
    gpu.F_上传(dev_y, array("f", [2.0]) * n)

    # 四、设参数并启动。参数顺序必须和内核签名一致。
    gpu.F_设置参数(kernel, 0, dev_x)
    gpu.F_设置参数(kernel, 1, dev_y)
    gpu.F_设置参数(kernel, 2, 2.5)
    gpu.F_设置参数(kernel, 3, n)
    gpu.F_启动(kernel, n, 256)
    gpu.F_同步()

    # 五、读回结果。y[0] 应该等于 2.5 * 1.0 + 2.0 = 4.5。
    result = array("f")
    result.frombytes(gpu.F_下载(dev_y))
    print(result[0])
```

输出：

```
gfx1035 | 6 个计算单元
4.5
```

两个容易忽略的细节：

- `gpu.F_上传` 收的是 `bytes` 类对象，`array("f", ...)` 要先 `.tobytes()`，或者直接传数组也可以（内部会转换）。
- `gpu.F_下载` 返回 `bytes`，用 `array.frombytes` 还原成浮点数组，不要用 `struct.unpack` 逐元素解。

---

## 三、接口总表

下面按层列出全部对外名字。示例列给的是最短可用写法，全部来自实际跑通的代码。

### 3.1 运行时层

| 名字 | 说明 | 示例 |
|---|---|---|
| `F_加载运行库(preferred=None)` | 加载 OpenCL 动态库并绑定 24 个函数。`preferred` 为空按默认顺序尝试。失败抛 `RuntimeError`，消息里列出试过哪些库 | `F_加载运行库()` |
| `F_错误说明(code)` | 错误码转中文原因 | `F_错误说明(-51)` → `"参数大小不匹配"` |
| `F_检查(code, what)` | 检查返回值，非 0 就抛 `显卡错误` | `F_检查(err, "写缓冲区")` |
| `runtime.cl` | 已解析的函数指针表，可直接当函数调用 | `runtime.cl.clFinish(gpu.F_队列())` |
| `BASIC_KERNELS` | 八类基础内核的源码字符串 | `gpu.F_编译(BASIC_KERNELS)` |

`runtime.cl` 里能直接用的原生函数（封装没覆盖的场景）：

| 函数 | 用途 |
|---|---|
| `clGetPlatformIDs` / `clGetPlatformInfo` | 枚举平台与平台属性 |
| `clGetDeviceIDs` / `clGetDeviceInfo` | 枚举设备、查任意设备项 |
| `clCreateContext` / `clCreateCommandQueue` | 自建上下文与队列（多队列时用） |
| `clCreateProgramWithSource` / `clBuildProgram` / `clGetProgramBuildInfo` | 编译源码、取编译日志 |
| `clCreateKernel` / `clGetKernelInfo` / `clSetKernelArg` / `clGetKernelWorkGroupInfo` | 建内核、查参数个数与工作组上限 |
| `clCreateBuffer` | 分配显存 |
| `clEnqueueWriteBuffer` / `clEnqueueReadBuffer` / `clEnqueueCopyBuffer` | 上传、下载、显存间拷贝 |
| `clEnqueueNDRangeKernel` / `clFinish` | 启动与同步 |
| `clRelease*` | 释放各类句柄 |

### 3.2 GpuContext

| 方法 | 说明 | 示例 |
|---|---|---|
| `F_初始化(device_index=0)` | 枚举 AMD 平台上的 GPU 设备，建上下文与队列，缓存设备信息；返回自身，可链式写 | `GpuContext().F_初始化(0)` |
| `F_信息()` | `GpuInfo` 只读快照 | `gpu.F_信息().全局内存` |
| `GpuContext.F_列出设备()` | 只列出 AMD 显卡的 `[(平台名, 设备名), …]`，多卡挑序号用 | `GpuContext.F_列出设备()` |
| `F_编译(source, options="")` | 编译源码；失败抛 `编译错误`，`.log` 是驱动编译日志 | `gpu.F_编译(BASIC_KERNELS, "-cl-fast-relaxed-math")` |
| `F_取内核(program, name)` | 按函数名取内核；名字写错时异常里带名字 | `gpu.F_取内核(program, "gemm")` |
| `F_分配显存(size, flags=CL_MEM_READ_WRITE)` | 分配显存，失败抛 `显卡错误` | `gpu.F_分配显存(n * 4, CL_MEM_READ_ONLY)` |
| `F_上传(buf, data, size=None)` | 阻塞上传；`data` 可以是 `bytes`、`bytearray`、`memoryview`、`array` | `gpu.F_上传(dev_x, x.tobytes())` |
| `F_下载(buf, size=None)` | 阻塞下载，返回 `bytes`；不传长度读满整个缓冲区 | `gpu.F_下载(dev_y)` |
| `F_设置参数(kernel, index, value)` | 设参数：`GpuBuffer`、`int`、`float` 三种 | `gpu.F_设置参数(kernel, 3, n)` |
| `F_设置本地内存(kernel, index, size)` | 为 `__local` 参数声明字节数 | `gpu.F_设置本地内存(kernel, 2, 4096)` |
| `F_启动(kernel, global, local=None)` | 一维启动，global 自动向上取整；`local` 省略时取 256 与设备上限的较小值 | `gpu.F_启动(kernel, n, 256)` |
| `F_启动二维(kernel, gx, gy, lx, ly)` | 二维启动，两个维度都必须整除，且 `lx*ly` 不超上限 | `gpu.F_启动二维(kernel, n, n, 16, 16)` |
| `F_工作组上限(kernel)` | 该内核在本设备的本地工作组上限 | `gpu.F_工作组上限(kernel)` |
| `F_同步()` | 等待已入队任务全部完成 | `gpu.F_同步()` |
| `F_队列()` / `F_设备()` / `F_上下文()` | 原生句柄（整数），交给 `cl*` 函数或手写调用 | `gpu.F_队列()` |
| `F_释放()` | 释放队列与上下文，重复调用无害；`with` 退出时自动调用 | `gpu.F_释放()` |

### 3.3 资源对象

| 类型 | 公开成员 | 说明 |
|---|---|---|
| `GpuBuffer` | `F_句柄()`、`F_字节数()`、`F_释放()`、`F_已释放()` | `F_句柄()` 是原生 `cl_mem` 句柄，`F_字节数()` 是分配时的容量 |
| `GpuProgram` | `F_句柄()`、`F_释放()` | 一个程序可含多个内核函数 |
| `GpuKernel` | `F_句柄()`、`F_参数个数()`、`F_释放()` | `F_参数个数()` 用于参数检查，也是你核对签名的好帮手 |

三者都支持 `with`，也都在垃圾回收时释放；**关闭后再用会抛 `ValueError`**，而不是给驱动送一个野指针。

### 3.4 GpuInfo

| 字段 | 含义 | 字段 | 含义 |
|---|---|---|---|
| `平台名` | 平台名 | `计算单元数` | 计算单元数 |
| `平台厂商` | 平台厂商 | `最高频率` | 最高频率 |
| `平台版本` | 平台版本 | `最大工作组` | 全局最大工作组 |
| `设备名` | 设备名 | `全局内存` | 全局内存字节数 |
| `设备厂商` | 设备厂商 | `本地内存` | 本地内存字节数 |
| `设备版本` | 设备版本 | `最大分配` | 单次最大分配 |
| `驱动版本` | 驱动版本 | `共享内存` | 是否与主机共享内存 |
| `OpenCL_C版本` | OpenCL C 版本 | `支持双精度` | 是否支持双精度 |
| `扩展列表` | 扩展列表 | — | — |

### 3.5 主机侧辅助

| 函数 | 说明 | 示例 |
|---|---|---|
| `F_格式化字节(value)` | 字节数转易读容量 | `F_格式化字节(6_662_400_000)` → `"6.20 GB"` |
| `F_格式化数量(value)` | 整数加千位分隔符 | `F_格式化数量(16777216)` → `"16,777,216"` |

### 3.6 数据与参数映射

| Python 侧 | 内核侧 | 说明 |
|---|---|---|
| `bytes` / `bytearray` / `memoryview` / `array` | — | `F_上传` 接受，按原始字节搬运 |
| `GpuBuffer` | `__global float*`、`__global float4*` 等 | 只传缓冲区，地址由驱动算 |
| `int`（0 ≤ v < 2³²） | `unsigned int` | 按无符号 32 位编码 |
| `int`（−2³¹ ≤ v < 0） | `int` | 按有符号 32 位编码 |
| `float` | `float` | 按单精度编码 |
| `F_设置本地内存(k, i, size)` | `__local float*` 等 | 只给字节数，不给地址 |

`bool` 会被明确拒绝（`TypeError`），超出 32 位的整数会抛 `OverflowError`。这两种情况都容易写错却难以察觉，所以在接口层直接拦住。

### 3.7 异常体系

| 异常 | 何时抛 | 携带的信息 |
|---|---|---|
| `显卡错误` | 任意 OpenCL 调用返回非 0 | `code`（错误码）、`what`（出错的调用）、中文消息 |
| `编译错误` | 内核编译失败 | 继承上者，另有 `log`：驱动编译日志全文 |
| `ValueError` | 越界、已释放对象、尺寸不合法 | 具体是哪个参数、期望是什么 |
| `IndexError` | 参数序号越界 | 该内核实际声明了几个参数 |
| `OverflowError` / `TypeError` | 参数类型或范围不对 | 期望的类型 |
| `RuntimeError` | 找不到 OpenCL 运行库或平台 | 尝试过的库名与原因 |

标准用法：

```python
try:
    program = gpu.F_编译(source)
except 编译错误 as error:
    print("编译失败，驱动说：")
    print(error.log)
```

### 3.8 接口契约：保护什么，不保护什么

**接口替你做的事**

| 保护 | 具体行为 |
|---|---|
| 资源泄漏 | 上下文、程序、内核、缓冲区都会自动释放；重复 `F_释放()` 无害 |
| 使用已释放对象 | 每次操作检查关闭标记，抛 `ValueError` |
| 参数序号越界 | 先查 `CL_KERNEL_NUM_ARGS`，在进入驱动前抛 `IndexError` |
| 传输越界 | `F_上传` / `F_下载` 拒绝超过缓冲区容量的字节数 |
| 一维启动缺角 | `F_启动` 把 global 向上取整到 local 的整数倍 |
| 二维启动错配 | `F_启动二维` 校验两个维度都整除，并检查 `lx*ly` 不超设备上限 |
| 工作组过大 | `F_启动` 检查 `local` 不超过设备上限 |
| 编译错误被吞 | 抛 `编译错误`，带驱动原始日志 |
| 环境缺失 | 依次尝试 `OpenCL.dll` 与 `amdocl64.dll` |
| 非 AMD 平台 | 枚举时直接跳过，Intel、NVIDIA 的设备不会混进序号 |

**接口不管、由调用方负责的事**

| 责任 | 说明 | 怎么避免 |
|---|---|---|
| 内核签名一致 | 参数顺序、类型不做校验 | 内核与 `F_设置参数` 紧挨着写，改一个就改另一个 |
| 同步时机 | 只有 `F_同步()` / `F_下载()` 会等待 | 读回前 `F_同步`，计时末尾只同步一次 |
| 线程安全 | 一个上下文一条队列，不支持多线程同时入队 | 每线程一个 `GpuContext`，或加锁串行化 |
| 缓冲区存活 | 任务完成前销毁缓冲区没有意义 | 让 `with` 块覆盖到 `F_同步()` 之后 |
| 数值正确性 | 库里不做任何参考校验 | 每个内核自己写一份 CPU 参考实现，逐元素比对 |

**保留灵活性的三个口子**

1. `gpu.F_队列()`、`gpu.F_设备()`、`gpu.F_上下文()` 交出原生句柄，`clEnqueueCopyBuffer`、自定义事件、多队列这些能力不用改库。
2. `runtime.cl` 暴露整张函数表，没封装的原生 API 直接调。
3. `F_编译(options=...)` 的编译选项原样透传驱动，`-cl-fast-relaxed-math`、`-cl-mad-enable` 之类不用改库代码。

设计上刻意不做两件事：**不隐藏自动同步**（否则性能不可预期），**不在库里吞错误**（Python 侧抛异常比直接退出更合适，宿主机可以重试或降级）。

---

## 四、写内核的约定

内核以字符串内嵌，运行时由驱动编译，改算法不用重新安装任何东西。

1. **每个工作项负责一个输出元素**，开头写边界判断：`if (i < n)`。`F_启动` 会把 global 向上取整，多出来的工作项必须自己退出。
2. **一维内核本地工作组用 256**。本机设备上限是 256，正好取满。
3. **二维内核用 16×16**，配 16×16 分块的矩阵乘法。
4. **规模一律用参数传**，不要写死在源码里，否则改规模就要重新编译。

最小内核骨架：

```c
__kernel void saxpy(__global const float* x, __global float* y,
                    const float a, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}
```

想用向量化，把指针换成 `float4`，规模改成元素数除以四，其余不变（`BASIC_KERNELS` 里的 `saxpy4` 就是这么写的）。

---

## 五、计时：这一步最容易测错

核显会降频省电，启动一次就同步一次的话，显卡一直停在低频。正确做法三步：

```python
# 一、预热几轮，让显卡退出低频状态，不计时。
for _ in range(3):
    gpu.F_启动(kernel, n, 256)
gpu.F_同步()

# 二、连续入队，中间不等待。
start = time.perf_counter()
for _ in range(10):
    gpu.F_启动(kernel, n, 256)
# 三、只在末尾同步一次。
gpu.F_同步()
ms = (time.perf_counter() - start) * 1000.0 / 10
```

这三步的任务是通用的：任何内核计时都先预热、再连续入队、最后同步一次，把总时间除以启动次数。

还有一个坑：SAXPY 这类原地累加的内核，计时跑了十次之后 `y` 已经累加了十次，**校验前必须把初值写回去再算一次**，否则会误判失败。

---

## 六、把结果算对

Python 侧没有零拷贝校验工具，但用 `array` 比较足够快：

```python
result = array("f")
result.frombytes(gpu.F_下载(dev_y))
expected = array("f", [4.5]) * n
half = 1 << 20
ok = result[:half] == expected[:half] and result[-half:] == expected[-half:]
```

几条经验：

- 逐元素浮点运算，容差 `1e-5` 到 `1e-4`；本例是精确的 `4.5`，可以全等比较。
- **矩阵乘法不要用逐元素相对误差**：元素正负抵消接近零时，相对误差会放大到 1e-3 量级造成误报。改成按矩阵量级比较绝对误差：`max_abs_diff <= 2e-4 * max_abs_ref`。
- 输出里出现 `nan` 或 `inf` 一律判失败。
- 大数组比较用 `array` 的切片与 `==`，不要写 Python 循环逐元素判。

---

## 七、出错时看哪里

| 现象 | 原因与处理 |
|---|---|
| `RuntimeError: 加载 OpenCL 运行库失败` | 驱动没装或显卡不是 AMD；先在设备管理器确认驱动版本 |
| `RuntimeError: 没有找到 AMD 的 OpenCL 平台` | 运行库能加载，但枚举不到 AMD 平台，多数是驱动损坏或只装了别家的 OpenCL |
| `IndexError: 设备序号 0 越界` | 当前机器没有可用 AMD 显卡，或序号超过 AMD 设备数量 |
| `显卡错误：参数取值非法（-30）` | 通常是查询项的缓冲大小不对，例如把 `size_t` 当 4 字节读 |
| `IndexError：参数序号越界` | `F_设置参数` 的序号超过内核声明，用 `kernel.F_参数个数()` 核一下 |
| `编译错误` | 内核语法错，直接读异常的 `.log`，里面带行号 |
| `ValueError：local_size 超过设备上限` | 本机上限 256，改小 `local` |
| `ValueError：必须是 local 的整数倍` | `F_启动二维` 不做取整，自己把 global 补到整除 |
| 结果全零 | 忘了 `F_同步`，或内核提前 `return` |
| 结果部分错 | 边界判断写错，或者参数顺序和内核签名不一致 |

---

## 八、与 C++ AMDC 的对照

| C++ AMDC | PyAMDC | 备注 |
|---|---|---|
| `cl_load_library()` | `F_加载运行库()` | 相同，Python 版失败抛 `RuntimeError` |
| `cl_check(err, "...")` | `F_检查(code, "...")` | C++ 版打印后退出，Python 版抛异常 |
| `GpuContext gpu; gpu.init(0);` | `GpuContext().F_初始化(0)` | 返回自身，可链式写 |
| `gpu.build(source, options)` | `gpu.F_编译(source, options)` | 相同 |
| `gpu.kernel(program, "name")` | `gpu.F_取内核(program, "name")` | 相同 |
| `gpu.buffer(bytes, flags)` | `gpu.F_分配显存(size, flags)` | 相同 |
| `gpu.write(buf, ptr, bytes)` | `gpu.F_上传(buf, data, size=None)` | Python 版接受 bytes 类对象 |
| `gpu.read(buf, ptr, bytes)` | `gpu.F_下载(buf, size=None)` | Python 版返回 bytes |
| `gpu.set_arg(k, i, value)` | `gpu.F_设置参数(k, i, value)` | 相同 |
| — | `gpu.F_设置本地内存(k, i, size)` | Python 新增：本地内存只给大小 |
| `gpu.run(k, global, local)` | `gpu.F_启动(k, global, local=None)` | `local` 可省略 |
| `gpu.run2d(k, gx, gy, lx, ly)` | `gpu.F_启动二维(k, gx, gy, lx, ly)` | Python 版多了整除校验 |
| `gpu.finish()` | `gpu.F_同步()` | 相同 |
| `GpuBuffer`（移动语义） | `GpuBuffer`（`with` + 自动释放） | 语义一致，写法不同 |

---

## 九、当前边界

- **单命令队列**：没有多流并发和事件依赖，任务全部串行入队。
- **没有 numpy 零拷贝**：数据以 `bytes` 过边界，转换至少多拷一次；大数组频繁传输时这个开销会显现。
- **每次进程启动都重新编译内核**：几十毫秒量级，对交互式脚本无所谓，对毫秒级任务偏重。
- **只有单精度**：核显的 FP64 吞吐远低于 FP32，本层没做双精度路径。

---

## 十、从这里往哪走

1. 先把第二节的示例跑通，改成你要算的东西；改内核就是改字符串，改完重新 `F_编译`。
2. 需要减小 Python 与显存之间的拷贝，优先考虑让内核多做几步（例如一次传多个参数、把循环搬进内核），而不是反复 `F_下载` 回主机。
3. 想追性能，先按第五节把计时做对，再看瓶颈在访存还是计算：访存型内核换 `float4`，计算型内核调工作组。

> © 2026 谙弆悕博士（Ailan Anjuxi），All rights reserved.
