# PyAMDC

Python bindings for the AMDC compute layer. `ctypes` binds OpenCL directly: no `pyopencl`, no numpy, no vendor SDK.

PyAMDC is the bottom layer. For a full training framework see the sibling `PyAMDAI`, which locates this directory by relative position.

## Requirements

- Windows 10/11, 64-bit
- Python 3.9 or newer, 64-bit
- AMD GPU with OpenCL in the driver
- No third-party Python packages

## Layout

```text
PyAMDC/
├── pyamdc/
│   ├── __init__.py     public exports
│   ├── runtime.py      library loading, error codes, exceptions
│   ├── gpu.py          GpuContext and resource wrappers
│   └── kernels.py      embedded OpenCL C sources
├── tutorial.md         compact walkthrough
└── readme*.md          this documentation
```

The package is used from the workspace as a sibling: `PyAMDAI` injects `PyAMDC/` into `sys.path` before importing it, so no installation step is needed for that path. `pip install pyamdc` remains available for standalone use.

## Quick start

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

## API summary

| Call | Meaning |
|---|---|
| `GpuContext().init(device_index=0)` | enumerate AMD GPUs, create context and queue; returns self |
| `gpu.info()` | `GpuInfo`: device name, compute units, memory, limits, fp64, extensions |
| `GpuContext.list_devices()` | `[(platform, device), …]` for AMD GPUs only |
| `gpu.build(source, options="")` | compile OpenCL C; failure raises `BuildError` with the driver log |
| `gpu.get_kernel(program, name)` | fetch a kernel by name |
| `gpu.alloc_buffer(size, flags=CL_MEM_READ_WRITE)` | allocate device memory |
| `gpu.upload` / `gpu.download` | blocking transfers, with optional `size` and `offset` |
| `gpu.copy_buffer` / `gpu.fill_buffer` | device-side copy and 4-byte-pattern fill |
| `gpu.set_arg` / `gpu.set_local_arg` / `gpu.set_arg_wide` | kernel arguments, local memory size, 64-bit values |
| `gpu.launch` / `launch_2d` / `launch_3d` | 1D/2D/3D launches with divisibility checks |
| `gpu.work_group_limit` / `gpu.synchronize` / `gpu.time_it` | limits, wait, timed launch |
| `gpu.queue()` / `device()` / `context()` | raw handles for calls the wrapper does not cover |

`GpuBuffer`, `GpuProgram` and `GpuKernel` release themselves on scope exit or `with` exit; `release()` is safe to repeat. Errors are `GpuError` and its subclasses: `BuildError`, `ArgumentError`, `ReleasedError`, `DeviceUnavailableError`. `error_text(code)` returns readable reasons and the messages are in English.

## Boundaries

One command queue per context, no event dependencies, no numpy zero copy, kernels recompile on each process start, single precision only. Read [tutorial.md](tutorial.md) for kernel conventions, timing, and error diagnosis.

## License

See [LICENSE](LICENSE).
