"""Embedded OpenCL C sources, compiled by the driver at runtime; no .cl files needed.

Each work item handles one output element, and sizes are passed in as arguments
so the same kernel works for any length.
"""

BASIC_KERNELS = r"""
// y = a * x + y, scalar version; length need not be aligned.
__kernel void saxpy(__global const float* x, __global float* y, const float a, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

// y = a * x + y, float4 version; length must be a multiple of four.
__kernel void saxpy4(__global const float4* x, __global float4* y, const float a, const unsigned int n4) {
    const unsigned int i = get_global_id(0);
    if (i < n4) {
        y[i] = a * x[i] + y[i];
    }
}

// c = a + b, scalar version.
__kernel void vec_add(__global const float* a, __global const float* b, __global float* c,
                      const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

// c = a + b, float4 version.
__kernel void vec_add4(__global const float4* a, __global const float4* b, __global float4* c,
                       const unsigned int n4) {
    const unsigned int i = get_global_id(0);
    if (i < n4) {
        c[i] = a[i] + b[i];
    }
}

// 16x16 tiled square matrix multiply; the order must be divisible by 16.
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

// Reduction pass 1: each work group sums a slice and writes its partial result.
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

// Reduction pass 2: a single work group folds the partial sums into one value.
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

// Dot product pass 1: each work group computes a partial inner product.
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

// Element-wise transcendental map, useful for measuring special-function throughput.
__kernel void math_map(__global const float* x, __global float* y, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        const float v = x[i];
        y[i] = sin(v) * exp(-fabs(v)) + sqrt(fabs(v));
    }
}

// Monte Carlo pi: each work item samples points with an LCG; the group sums hits.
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

// One 2D heat step: borders stay fixed, interior cells average their four neighbors.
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


# AI math kernels: compiled by the framework layer through GpuContext.
AI_KERNELS = r"""
__kernel void gemm_ex(__global const float* A, __global const float* B, __global float* C,
                      const unsigned int M, const unsigned int N, const unsigned int K,
                      const int trans_a, const int trans_b) {
    const unsigned int tx = get_local_id(0);
    const unsigned int ty = get_local_id(1);
    const unsigned int row = get_group_id(1) * 16 + ty;
    const unsigned int col = get_group_id(0) * 16 + tx;
    __local float tile_a[16][16];
    __local float tile_b[16][16];
    float acc = 0.0f;
    const unsigned int tiles = (K + 15) / 16;
    for (unsigned int t = 0; t < tiles; ++t) {
        const unsigned int ka = t * 16 + tx;
        const unsigned int kb = t * 16 + ty;
        float av = 0.0f;
        if (row < M && ka < K) {
            av = trans_a ? A[ka * M + row] : A[row * K + ka];
        }
        tile_a[ty][tx] = av;
        float bv = 0.0f;
        if (kb < K && col < N) {
            bv = trans_b ? B[col * K + kb] : B[kb * N + col];
        }
        tile_b[ty][tx] = bv;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (unsigned int k = 0; k < 16; ++k) {
            acc += tile_a[ty][k] * tile_b[k][tx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

__kernel void add_bias(__global float* t, __global const float* bias,
                       const unsigned int rows, const unsigned int cols) {
    const unsigned int c = get_global_id(0);
    const unsigned int r = get_global_id(1);
    if (c < cols && r < rows) {
        t[r * cols + c] += bias[c];
    }
}

__kernel void relu_fwd(__global float* t, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        t[i] = fmax(t[i], 0.0f);
    }
}

__kernel void relu_bwd(__global const float* z, __global float* dz, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        dz[i] = z[i] > 0.0f ? dz[i] : 0.0f;
    }
}

__kernel void gelu_fwd(__global float* t, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        const float x = t[i];
        t[i] = 0.5f * x * (1.0f + erf(x * 0.70710678f));
    }
}

__kernel void gelu_bwd(__global const float* z, __global float* dz, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        const float x = z[i];
        const float cdf = 0.5f * (1.0f + erf(x * 0.70710678f));
        const float pdf = 0.39894228f * exp(-0.5f * x * x);
        dz[i] *= cdf + x * pdf;
    }
}

__kernel void layernorm_fwd(__global const float* x, __global const float* gamma,
                            __global const float* beta, __global float* y,
                            __global float* mean_out, __global float* inv_out,
                            const unsigned int cols, const float eps) {
    const unsigned int row = get_group_id(0);
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    __local float scratch[256];
    __global const float* base = x + row * cols;
    float sum = 0.0f;
    for (unsigned int c = lid; c < cols; c += group_size) {
        sum += base[c];
    }
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mean = scratch[0] / cols;
    float sq = 0.0f;
    for (unsigned int c = lid; c < cols; c += group_size) {
        const float d = base[c] - mean;
        sq += d * d;
    }
    scratch[lid] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(scratch[0] / cols + eps);
    for (unsigned int c = lid; c < cols; c += group_size) {
        y[row * cols + c] = (base[c] - mean) * inv * gamma[c] + beta[c];
    }
    if (lid == 0) {
        mean_out[row] = mean;
        inv_out[row] = inv;
    }
}

__kernel void layernorm_bwd(__global const float* x, __global const float* gamma,
                            __global const float* dout, __global const float* mean_in,
                            __global const float* inv_in, __global float* dx,
                            const unsigned int cols) {
    const unsigned int row = get_group_id(0);
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    __local float scratch_a[256];
    __local float scratch_b[256];
    const float mean = mean_in[row];
    const float inv = inv_in[row];
    float s1 = 0.0f;
    float s2 = 0.0f;
    for (unsigned int c = lid; c < cols; c += group_size) {
        const unsigned int index = row * cols + c;
        const float xhat = (x[index] - mean) * inv;
        const float dhat = dout[index] * gamma[c];
        s1 += dhat;
        s2 += dhat * xhat;
    }
    scratch_a[lid] = s1;
    scratch_b[lid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch_a[lid] += scratch_a[lid + s];
            scratch_b[lid] += scratch_b[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mean_dhat = scratch_a[0] / cols;
    const float mean_dhat_xhat = scratch_b[0] / cols;
    for (unsigned int c = lid; c < cols; c += group_size) {
        const unsigned int index = row * cols + c;
        const float xhat = (x[index] - mean) * inv;
        const float dhat = dout[index] * gamma[c];
        dx[index] = inv * (dhat - mean_dhat - xhat * mean_dhat_xhat);
    }
}

__kernel void layernorm_param_grad(__global const float* x, __global const float* dout,
                                   __global const float* mean_in, __global const float* inv_in,
                                   __global float* dgamma, __global float* dbeta,
                                   const unsigned int rows, const unsigned int cols) {
    const unsigned int c = get_global_id(0);
    if (c >= cols) {
        return;
    }
    float grad_gamma = 0.0f;
    float grad_beta = 0.0f;
    for (unsigned int r = 0; r < rows; ++r) {
        const float xhat = (x[r * cols + c] - mean_in[r]) * inv_in[r];
        grad_gamma += dout[r * cols + c] * xhat;
        grad_beta += dout[r * cols + c];
    }
    dgamma[c] += grad_gamma;
    dbeta[c] += grad_beta;
}

__kernel void bias_grad(__global const float* grad, __global float* out,
                        const unsigned int rows, const unsigned int cols) {
    const unsigned int c = get_global_id(0);
    if (c >= cols) {
        return;
    }
    float sum = 0.0f;
    for (unsigned int r = 0; r < rows; ++r) {
        sum += grad[r * cols + c];
    }
    out[c] = sum;
}

__kernel void softmax_ce_fwd(__global const float* logits, __global const float* targets,
                             __global float* probs, __global float* losses,
                             const unsigned int cols) {
    const unsigned int row = get_group_id(0);
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    __local float scratch[256];
    __global const float* base = logits + row * cols;
    float row_max = -INFINITY;
    for (unsigned int c = lid; c < cols; c += group_size) {
        row_max = fmax(row_max, base[c]);
    }
    scratch[lid] = row_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] = fmax(scratch[lid], scratch[lid + s]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float max_value = scratch[0];
    float sum = 0.0f;
    for (unsigned int c = lid; c < cols; c += group_size) {
        sum += exp(base[c] - max_value);
    }
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float total = scratch[0];
    for (unsigned int c = lid; c < cols; c += group_size) {
        probs[row * cols + c] = exp(base[c] - max_value) / total;
    }
    if (lid == 0) {
        const unsigned int target = (unsigned int)targets[row];
        losses[row] = -(base[target] - max_value) + log(total);
    }
}

__kernel void softmax_ce_bwd(__global const float* probs, __global const float* targets,
                             __global float* dlogits, const unsigned int cols,
                             const float inv_batch) {
    const unsigned int row = get_group_id(0);
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    const unsigned int target = (unsigned int)targets[row];
    for (unsigned int c = lid; c < cols; c += group_size) {
        float value = probs[row * cols + c];
        if (c == target) {
            value -= 1.0f;
        }
        dlogits[row * cols + c] = value * inv_batch;
    }
}

__kernel void sgd_update(__global float* param, __global const float* grad,
                         const float lr, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        param[i] -= lr * grad[i];
    }
}

__kernel void adam_update(__global float* param, __global const float* grad,
                          __global float* moment, __global float* velocity,
                          const float lr, const float bias_corr1, const float bias_corr2,
                          const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const float eps = 1e-8f;
        const float m = beta1 * moment[i] + (1.0f - beta1) * grad[i];
        const float v = beta2 * velocity[i] + (1.0f - beta2) * grad[i] * grad[i];
        moment[i] = m;
        velocity[i] = v;
        param[i] -= lr * (m / bias_corr1) / (sqrt(v / bias_corr2) + eps);
    }
}

__kernel void fill_value(__global float* t, const float value, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        t[i] = value;
    }
}

__kernel void softmax_mask_fwd(__global const float* scores, __global float* probs,
                               const unsigned int cols, const float scale) {
    const unsigned int row = get_group_id(0);
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    __local float scratch[256];
    __global const float* base = scores + row * cols;
    float row_max = -INFINITY;
    for (unsigned int c = lid; c < cols; c += group_size) {
        const float value = c > row ? -INFINITY : base[c] * scale;
        row_max = fmax(row_max, value);
    }
    scratch[lid] = row_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] = fmax(scratch[lid], scratch[lid + s]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float max_value = scratch[0];
    float sum = 0.0f;
    for (unsigned int c = lid; c < cols; c += group_size) {
        const float value = c > row ? -INFINITY : base[c] * scale;
        sum += exp(value - max_value);
    }
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float total = scratch[0];
    for (unsigned int c = lid; c < cols; c += group_size) {
        probs[row * cols + c] = c > row ? 0.0f : exp(base[c] * scale - max_value) / total;
    }
}

__kernel void softmax_mask_bwd(__global const float* probs, __global const float* dprobs,
                               __global float* ds, const unsigned int cols, const float scale) {
    const unsigned int row = get_group_id(0);
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    __local float scratch[256];
    float dot = 0.0f;
    for (unsigned int c = lid; c < cols; c += group_size) {
        dot += probs[row * cols + c] * dprobs[row * cols + c];
    }
    scratch[lid] = dot;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float total = scratch[0];
    for (unsigned int c = lid; c < cols; c += group_size) {
        const unsigned int index = row * cols + c;
        ds[index] = scale * probs[index] * (dprobs[index] - total);
    }
}

__kernel void copy_rect(__global const float* src, const unsigned int src_cols,
                        __global float* dst, const unsigned int dst_cols,
                        const unsigned int src_row, const unsigned int src_col,
                        const unsigned int dst_row, const unsigned int dst_col,
                        const unsigned int rows, const unsigned int cols) {
    const unsigned int c = get_global_id(0);
    const unsigned int r = get_global_id(1);
    if (c < cols && r < rows) {
        dst[(dst_row + r) * dst_cols + dst_col + c] = src[(src_row + r) * src_cols + src_col + c];
    }
}

__kernel void accum_rect(__global const float* src, const unsigned int src_cols,
                         __global float* dst, const unsigned int dst_cols,
                         const unsigned int dst_row, const unsigned int dst_col,
                         const unsigned int rows, const unsigned int cols) {
    const unsigned int c = get_global_id(0);
    const unsigned int r = get_global_id(1);
    if (c < cols && r < rows) {
        dst[(dst_row + r) * dst_cols + dst_col + c] += src[r * src_cols + c];
    }
}

__kernel void axpy_values(__global float* a, __global const float* b,
                          const float alpha, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        a[i] += alpha * b[i];
    }
}

__kernel void scale_values(__global float* a, const float alpha, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        a[i] *= alpha;
    }
}

__kernel void embedding_lookup(__global const float* table, __global const float* indices,
                               __global float* out, const unsigned int n,
                               const unsigned int k_window, const unsigned int d) {
    const unsigned int i = get_global_id(1);
    const unsigned int j = get_global_id(0);
    if (i >= n || j >= k_window * d) {
        return;
    }
    const unsigned int slot = j / d;
    const unsigned int dim = j % d;
    const unsigned int token = (unsigned int)indices[i * k_window + slot];
    out[i * k_window * d + j] = table[token * d + dim];
}

inline void atomic_add_float(__global float* target, const float value) {
    volatile __global int* raw = (volatile __global int*)target;
    int old = *raw;
    while (true) {
        const int next = as_int(as_float(old) + value);
        const int seen = atomic_cmpxchg(raw, old, next);
        if (seen == old) {
            return;
        }
        old = seen;
    }
}

__kernel void embedding_backward(__global float* table, __global const float* indices,
                                 __global const float* grad, const unsigned int n,
                                 const unsigned int k_window, const unsigned int d) {
    const unsigned int i = get_global_id(1);
    const unsigned int j = get_global_id(0);
    if (i >= n || j >= k_window * d) {
        return;
    }
    const unsigned int slot = j / d;
    const unsigned int dim = j % d;
    const unsigned int token = (unsigned int)indices[i * k_window + slot];
    atomic_add_float(&table[token * d + dim], grad[i * k_window * d + j]);
}

__kernel void sigmoid_fwd(__global float* t, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        t[i] = 1.0f / (1.0f + exp(-t[i]));
    }
}

__kernel void sigmoid_bwd(__global const float* y, __global float* dy, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        dy[i] *= y[i] * (1.0f - y[i]);
    }
}

__kernel void tanh_fwd(__global float* t, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        t[i] = tanh(t[i]);
    }
}

__kernel void tanh_bwd(__global const float* y, __global float* dy, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        dy[i] *= 1.0f - y[i] * y[i];
    }
}

__kernel void multiply_values(__global float* a, __global const float* b, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        a[i] *= b[i];
    }
}

__kernel void softmax_fwd(__global const float* x, __global float* probs, const unsigned int cols) {
    const unsigned int row = get_group_id(0);
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    __local float scratch[256];
    __global const float* base = x + row * cols;
    float row_max = -INFINITY;
    for (unsigned int c = lid; c < cols; c += group_size) {
        row_max = fmax(row_max, base[c]);
    }
    scratch[lid] = row_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] = fmax(scratch[lid], scratch[lid + s]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float max_value = scratch[0];
    float sum = 0.0f;
    for (unsigned int c = lid; c < cols; c += group_size) {
        sum += exp(base[c] - max_value);
    }
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float total = scratch[0];
    for (unsigned int c = lid; c < cols; c += group_size) {
        probs[row * cols + c] = exp(base[c] - max_value) / total;
    }
}

__kernel void mse_fwd(__global const float* pred, __global const float* target,
                      __global float* losses, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        const float diff = pred[i] - target[i];
        losses[i] = diff * diff;
    }
}

__kernel void mse_bwd(__global const float* pred, __global const float* target,
                      __global float* grad, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        grad[i] = 2.0f * (pred[i] - target[i]) / n;
    }
}

__kernel void bce_fwd(__global const float* pred, __global const float* target,
                      __global float* losses, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        const float p = clamp(pred[i], 1e-7f, 1.0f - 1e-7f);
        const float t = target[i];
        losses[i] = -t * log(p) - (1.0f - t) * log(1.0f - p);
    }
}

__kernel void bce_bwd(__global const float* pred, __global const float* target,
                      __global float* grad, const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        const float p = clamp(pred[i], 1e-7f, 1.0f - 1e-7f);
        grad[i] = (p - target[i]) / (p * (1.0f - p)) / n;
    }
}

__kernel void sgd_momentum_update(__global float* param, __global const float* grad,
                                  __global float* velocity, const float lr,
                                  const float momentum, const float weight_decay,
                                  const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        const float v = momentum * velocity[i] + grad[i];
        velocity[i] = v;
        param[i] -= lr * (v + weight_decay * param[i]);
    }
}

__kernel void adamw_update(__global float* param, __global const float* grad,
                           __global float* moment, __global float* velocity,
                           const float lr, const float weight_decay,
                           const float bias_corr1, const float bias_corr2,
                           const unsigned int n) {
    const unsigned int i = get_global_id(0);
    if (i < n) {
        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const float eps = 1e-8f;
        const float m = beta1 * moment[i] + (1.0f - beta1) * grad[i];
        const float v = beta2 * velocity[i] + (1.0f - beta2) * grad[i] * grad[i];
        moment[i] = m;
        velocity[i] = v;
        param[i] *= 1.0f - lr * weight_decay;
        param[i] -= lr * (m / bias_corr1) / (sqrt(v / bias_corr2) + eps);
    }
}

__kernel void sum_squares(__global const float* values, __global float* result, const unsigned int n) {
    const unsigned int lid = get_local_id(0);
    const unsigned int group_size = get_local_size(0);
    __local float scratch[256];
    float sum = 0.0f;
    for (unsigned int i = lid; i < n; i += group_size) {
        sum += values[i] * values[i];
    }
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned int s = group_size >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        result[0] = scratch[0];
    }
}
"""
