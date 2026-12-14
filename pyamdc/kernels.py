"""基础内核源码：全部以字符串内嵌，运行时由显卡驱动编译，不需要额外的 .cl 文件。

约定：每个工作项负责一个输出元素，规模类参数一律由调用方传入，方便改规模而不用改内核。
"""

BASIC_KERNELS = r"""
// y = a * x + y，标量版，长度不要求对齐。
__kernel void saxpy(__global const float* x, __global float* y, const float a, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

// y = a * x + y，float4 版，长度必须是四的倍数。
__kernel void saxpy4(__global const float4* x, __global float4* y, const float a, const unsigned int n4) {
    const unsigned int i = get_global_id(0);
    if (i < n4) {
        y[i] = a * x[i] + y[i];
    }
}

// c = a + b，标量版。
__kernel void vec_add(__global const float* a, __global const float* b, __global float* c,
                      const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

// c = a + b，float4 版。
__kernel void vec_add4(__global const float4* a, __global const float4* b, __global float4* c,
                       const unsigned int n4) {
    const unsigned int i = get_global_id(0);
    if (i < n4) {
        c[i] = a[i] + b[i];
    }
}

// 16x16 分块的方阵乘法，要求阶数能被 16 整除。
__kernel void gemm(__global const float* A, __global const float* B, __global float* C,
                   const unsigned int n) {
    const unsigned int tx = get_local_id(0);
    const unsigned int ty = get_local_id(1);
    const unsigned int row = get_group_id(1) * 16 + ty;
    const unsigned int col = get_group_id(0) * 16 + tx;
    __local float tile_a[16][16];
    __local float tile_b[16][16];
    float acc = 0.0f;
    for (unsigned int t = 0; t < n; t += 16) {
        tile_a[ty][tx] = A[row * n + t + tx];
        tile_b[ty][tx] = B[(t + ty) * n + col];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (unsigned int k = 0; k < 16; ++k) {
            acc += tile_a[ty][k] * tile_b[k][tx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    C[row * n + col] = acc;
}

// 第一级归约：每个工作组算一段和，结果按工作组编号写出。
__kernel void reduce_partial(__global const float* x, __global float* out, __local float* scratch,
                             const unsigned int n, const unsigned int groups) {
    const unsigned int gid = get_group_id(0);
    const unsigned int lid = get_local_id(0);
    const unsigned int lsize = get_local_size(0);
    float sum = 0.0f;
    for (unsigned int i = gid * lsize + lid; i < n; i += groups * lsize) {
        sum += x[i];
    }
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int step = lsize / 2; step > 0; step >>= 1) {
        if (lid < step) {
            scratch[lid] += scratch[lid + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        out[gid] = scratch[lid];
    }
}

// 第二级归约：把第一级的分段和收成一个数，单个工作组完成。
__kernel void reduce_final(__global const float* in, __global float* out, __local float* scratch,
                           const unsigned int m) {
    const unsigned int lid = get_local_id(0);
    const unsigned int lsize = get_local_size(0);
    float sum = 0.0f;
    for (unsigned int i = lid; i < m; i += lsize) {
        sum += in[i];
    }
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int step = lsize / 2; step > 0; step >>= 1) {
        if (lid < step) {
            scratch[lid] += scratch[lid + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        out[0] = scratch[lid];
    }
}

// 第一级点积：每个工作组算一段内积。
__kernel void dot_partial(__global const float* a, __global const float* b, __global float* out,
                          __local float* scratch, const unsigned int n, const unsigned int groups) {
    const unsigned int gid = get_group_id(0);
    const unsigned int lid = get_local_id(0);
    const unsigned int lsize = get_local_size(0);
    float sum = 0.0f;
    for (unsigned int i = gid * lsize + lid; i < n; i += groups * lsize) {
        sum += a[i] * b[i];
    }
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int step = lsize / 2; step > 0; step >>= 1) {
        if (lid < step) {
            scratch[lid] += scratch[lid + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        out[gid] = scratch[lid];
    }
}

// 逐元素超越函数，用来考察特殊函数单元的吞吐。
__kernel void math_map(__global const float* x, __global float* y, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        const float v = x[i];
        y[i] = sin(v) * exp(-fabs(v)) + sqrt(fabs(v));
    }
}

// 蒙特卡洛估算圆周率：每个工作项用线性同余生成器抽若干点，工作组内先求和。
__kernel void monte_carlo_pi(__global unsigned int* out, __local unsigned int* scratch,
                             const unsigned int samples_per_item) {
    const unsigned int gid = get_group_id(0);
    const unsigned int lid = get_local_id(0);
    const unsigned int lsize = get_local_size(0);
    unsigned int state = (gid * 1973u + lid * 9277u) * 26699u + 1u;
    unsigned int hits = 0u;
    for (unsigned int i = 0; i < samples_per_item; ++i) {
        state = state * 1664525u + 1013904223u;
        const float ux = (float)(state >> 8) / 16777216.0f;
        state = state * 1664525u + 1013904223u;
        const float uy = (float)(state >> 8) / 16777216.0f;
        hits += (ux * ux + uy * uy <= 1.0f) ? 1u : 0u;
    }
    scratch[lid] = hits;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int step = lsize / 2; step > 0; step >>= 1) {
        if (lid < step) {
            scratch[lid] += scratch[lid + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        out[gid] = scratch[lid];
    }
}

// 二维热传导一步：边界保持不动，内部取上下左右四点平均。
__kernel void heat_step(__global const float* src, __global float* dst, const unsigned int n) {
    const unsigned int x = get_global_id(0);
    const unsigned int y = get_global_id(1);
    const unsigned int i = y * n + x;
    if (x == 0 || y == 0 || x >= n - 1 || y >= n - 1) {
        dst[i] = src[i];
        return;
    }
    dst[i] = 0.25f * (src[i - 1] + src[i + 1] + src[i - n] + src[i + n]);
}
"""
