// Fast PagedAttention reads: a gather + GEMM path for prompt chunks and a split
// kernel for single query tokens. All entry points use C linkage for Rust FFI.
//
// Cache layout: [num_blocks, num_kv_heads, head_dim, block_size].

#include <cstdint>
#include <cmath>
#include <cuda_fp16.h>
#include "fp8.cuh"

// Cache element encodings. Keep in sync with `CacheEncoding` in fast_attention.rs.
constexpr int32_t CACHE_F16 = 0;
constexpr int32_t CACHE_E4M3 = 1;
constexpr int32_t CACHE_E5M2 = 2;
constexpr int32_t CACHE_I8 = 3;

// INT8 elements are scaled per (KV head, channel): `scales` is
// [num_kv_heads, head_dim] and only read for that encoding.
template <int32_t ENCODING>
__device__ inline float cache_load(
    const void* cache, int64_t index, const float* scales, int64_t channel) {
    if constexpr (ENCODING == CACHE_F16) {
        return __half2float(static_cast<const __half*>(cache)[index]);
    } else if constexpr (ENCODING == CACHE_I8) {
        return static_cast<float>(static_cast<const int8_t*>(cache)[index]) * scales[channel];
    } else {
        return fp8_to_float(static_cast<const uint8_t*>(cache)[index], ENCODING == CACHE_E5M2);
    }
}

__device__ inline float warp_max(float value) {
    for (int shift = 16; shift > 0; shift >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, shift));
    }
    return value;
}

__device__ inline float warp_sum(float value) {
    for (int shift = 16; shift > 0; shift >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, shift);
    }
    return value;
}

// Reduce over a block of WARPS full warps. `slots` holds one float per warp.
template <int WARPS>
__device__ inline float block_max(float value, float* slots) {
    value = warp_max(value);
    if (threadIdx.x % 32 == 0) slots[threadIdx.x / 32] = value;
    __syncthreads();
    value = slots[0];
    for (int warp = 1; warp < WARPS; warp++) value = fmaxf(value, slots[warp]);
    __syncthreads();
    return value;
}

template <int WARPS>
__device__ inline float block_total(float value, float* slots) {
    value = warp_sum(value);
    if (threadIdx.x % 32 == 0) slots[threadIdx.x / 32] = value;
    __syncthreads();
    value = slots[0];
    for (int warp = 1; warp < WARPS; warp++) value += slots[warp];
    __syncthreads();
    return value;
}

// ── Prompt chunks: gather, arrange, softmax, scatter ──────────────────────

constexpr int COPY_THREADS = 128;

// Copy one sequence's cached keys or values to contiguous F16
// [num_kv_heads, head_dim, seq_len]. One thread block per (cache block, head).
template <int32_t ENCODING>
__global__ void gather_cache_kernel(
    __half* __restrict__ output,
    const void* __restrict__ cache,
    const int32_t* __restrict__ block_table,
    int64_t seq_len,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t block_size,
    const float* __restrict__ scales) {
    int64_t block = blockIdx.x / num_kv_heads;
    int64_t head = blockIdx.x % num_kv_heads;
    int64_t source = (block_table[block] * num_kv_heads + head) * head_dim * block_size;
    int64_t target = head * head_dim * seq_len + block * block_size;
    int64_t visible = seq_len - block * block_size;

    for (int64_t i = threadIdx.x; i < head_dim * block_size; i += COPY_THREADS) {
        int64_t offset = i % block_size;
        if (offset >= visible) continue;
        float value = cache_load<ENCODING>(
            cache, source + i, scales, head * head_dim + i / block_size);
        output[target + (i / block_size) * seq_len + offset] = __float2half(value);
    }
}

// Reorder rows between [tokens, num_q_heads, head_dim] and
// [num_kv_heads, group * tokens, head_dim], where group = q heads per KV head.
// One thread block per (token, q head).
template <bool TO_GROUPED>
__global__ void regroup_rows_kernel(
    __half* __restrict__ output,
    const __half* __restrict__ input,
    int64_t tokens,
    int64_t num_q_heads,
    int64_t head_dim,
    float scale) {
    int64_t token = blockIdx.x / num_q_heads;
    int64_t q_head = blockIdx.x % num_q_heads;
    int64_t by_token = (token * num_q_heads + q_head) * head_dim;
    // KV head h serves q heads [h * group, (h + 1) * group), so the grouped rows
    // are simply ordered by q head and then token.
    int64_t by_head = (q_head * tokens + token) * head_dim;
    int64_t source = TO_GROUPED ? by_token : by_head;
    int64_t target = TO_GROUPED ? by_head : by_token;
    for (int64_t d = threadIdx.x; d < head_dim; d += COPY_THREADS) {
        output[target + d] = __float2half(__half2float(input[source + d]) * scale);
    }
}

constexpr int SOFTMAX_WARPS = 8;
constexpr int SOFTMAX_THREADS = SOFTMAX_WARPS * 32;

// In-place causal softmax over score rows [rows, seq_len]. Row r belongs to
// query token r % tokens, which sees `first_visible + r % tokens` keys.
__global__ void causal_softmax_kernel(
    __half* __restrict__ scores,
    int64_t tokens,
    int64_t seq_len,
    int64_t first_visible) {
    __shared__ float slots[SOFTMAX_WARPS];
    __half* row = scores + static_cast<int64_t>(blockIdx.x) * seq_len;
    int64_t visible = first_visible + blockIdx.x % tokens;

    // F16 GEMM can round a large score to infinity; keep it finite.
    auto load = [&](int64_t i) {
        float score = __half2float(row[i]);
        return score > 65504.0f ? 65504.0f : (score < -65504.0f ? -65504.0f : score);
    };

    float peak = -INFINITY;
    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < visible; i += SOFTMAX_THREADS) {
        float score = load(i);
        if (score > peak) {
            sum = sum * expf(peak - score) + 1.0f;
            peak = score;
        } else {
            sum += expf(score - peak);
        }
    }
    float row_peak = block_max<SOFTMAX_WARPS>(peak, slots);
    float total = block_total<SOFTMAX_WARPS>(sum * expf(peak - row_peak), slots);
    float inverse = 1.0f / total;

    for (int64_t i = threadIdx.x; i < seq_len; i += SOFTMAX_THREADS) {
        row[i] = __float2half(i < visible ? expf(load(i) - row_peak) * inverse : 0.0f);
    }
}

// ── Single query tokens: split over the context, then merge ───────────────
//
// Each (query item, q head) is divided into groups of SPLIT_KEYS consecutive
// keys. A thread block computes the softmax-weighted sum of its group relative to
// the group's own maximum, and a second kernel combines the groups.

constexpr int SPLIT_WARPS = 4;
constexpr int SPLIT_THREADS = SPLIT_WARPS * 32;
constexpr int SPLIT_KEYS = 256;
// Fields stored before the output vector of each partial: maximum, weight sum.
constexpr int64_t PARTIAL_HEADER = 2;

// `items` holds (token index, sequence index, visible keys) per query.
template <int32_t ENCODING>
__global__ void split_attention_kernel(
    float* __restrict__ partials,
    const __half* __restrict__ query,
    const void* __restrict__ key_cache,
    const void* __restrict__ value_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ items,
    int64_t num_splits,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t block_size,
    int64_t max_num_blocks_per_seq,
    float scale,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales) {
    extern __shared__ float s_products[];  // [lanes, SPLIT_KEYS]
    __shared__ float s_weights[SPLIT_KEYS];
    __shared__ float slots[SPLIT_WARPS];

    int64_t split = blockIdx.x % num_splits;
    int64_t q_head = (blockIdx.x / num_splits) % num_q_heads;
    const int32_t* item = items + 3 * (blockIdx.x / num_splits / num_q_heads);
    float* partial = partials + static_cast<int64_t>(blockIdx.x) * (PARTIAL_HEADER + head_dim);

    int64_t keys = item[2] - split * SPLIT_KEYS;
    if (keys <= 0) {
        if (threadIdx.x == 0) {
            partial[0] = -INFINITY;
            partial[1] = 0.0f;
        }
        return;
    }
    if (keys > SPLIT_KEYS) keys = SPLIT_KEYS;

    int64_t kv_head = q_head * num_kv_heads / num_q_heads;
    const __half* q = query + (item[0] * num_q_heads + q_head) * head_dim;
    const int32_t* table =
        block_tables + item[1] * max_num_blocks_per_seq + split * (SPLIT_KEYS / block_size);
    int64_t cache_stride = head_dim * block_size;
    int64_t num_blocks = (keys + block_size - 1) / block_size;

    // Each thread owns one key offset and every `lanes`-th dimension.
    int64_t lanes = SPLIT_THREADS / block_size;
    int64_t lane = threadIdx.x / block_size;
    int64_t offset = threadIdx.x % block_size;
    for (int64_t b = 0; b < num_blocks; b++) {
        int64_t physical = table[b];
        float product = 0.0f;
        if (physical < 0) {
            product = -INFINITY;
        } else if (b * block_size + offset < keys) {
            int64_t base = (physical * num_kv_heads + kv_head) * cache_stride + offset;
            for (int64_t d = lane; d < head_dim; d += lanes) {
                product += __half2float(q[d]) *
                           cache_load<ENCODING>(
                               key_cache, base + d * block_size, k_scales, kv_head * head_dim + d);
            }
        }
        s_products[lane * SPLIT_KEYS + b * block_size + offset] = product;
    }
    __syncthreads();

    float peak = -INFINITY;
    for (int64_t i = threadIdx.x; i < keys; i += SPLIT_THREADS) {
        float logit = 0.0f;
        for (int64_t l = 0; l < lanes; l++) logit += s_products[l * SPLIT_KEYS + i];
        logit *= scale;
        s_weights[i] = logit;
        peak = fmaxf(peak, logit);
    }
    peak = block_max<SPLIT_WARPS>(peak, slots);

    float sum = 0.0f;
    if (peak > -INFINITY) {
        for (int64_t i = threadIdx.x; i < keys; i += SPLIT_THREADS) {
            float weight = expf(s_weights[i] - peak);
            s_weights[i] = weight;
            sum += weight;
        }
    }
    sum = block_total<SPLIT_WARPS>(sum, slots);
    if (threadIdx.x == 0) {
        partial[0] = peak;
        partial[1] = sum;
    }
    if (!(peak > -INFINITY)) return;

    for (int64_t d = threadIdx.x; d < head_dim; d += SPLIT_THREADS) {
        float value = 0.0f;
        for (int64_t b = 0; b < num_blocks; b++) {
            int64_t physical = table[b];
            if (physical < 0) continue;
            int64_t base = (physical * num_kv_heads + kv_head) * cache_stride + d * block_size;
            int64_t first = b * block_size;
            int64_t count = keys - first < block_size ? keys - first : block_size;
            for (int64_t i = 0; i < count; i++) {
                value += s_weights[first + i] * cache_load<ENCODING>(
                    value_cache, base + i, v_scales, kv_head * head_dim + d);
            }
        }
        partial[PARTIAL_HEADER + d] = value;
    }
}

__global__ void merge_splits_kernel(
    __half* __restrict__ output,
    const float* __restrict__ partials,
    const int32_t* __restrict__ items,
    int64_t num_splits,
    int64_t num_q_heads,
    int64_t head_dim) {
    int64_t q_head = blockIdx.x % num_q_heads;
    int64_t token = items[3 * (blockIdx.x / num_q_heads)];
    int64_t stride = PARTIAL_HEADER + head_dim;
    const float* group = partials + static_cast<int64_t>(blockIdx.x) * num_splits * stride;

    float peak = -INFINITY;
    for (int64_t s = 0; s < num_splits; s++) peak = fmaxf(peak, group[s * stride]);

    for (int64_t d = threadIdx.x; d < head_dim; d += SPLIT_THREADS) {
        float total = 0.0f;
        float value = 0.0f;
        for (int64_t s = 0; s < num_splits; s++) {
            const float* partial = group + s * stride;
            // Empty groups have no output vector.
            if (partial[1] == 0.0f) continue;
            float weight = expf(partial[0] - peak);
            total += partial[1] * weight;
            value += partial[PARTIAL_HEADER + d] * weight;
        }
        output[(token * num_q_heads + q_head) * head_dim + d] =
            __float2half(total == 0.0f ? 0.0f : value / total);
    }
}

// ── Launch wrappers ───────────────────────────────────────────────────────

// Call `launch` with the encoding as a compile-time constant.
#define DISPATCH_ENCODING(encoding, launch)          \
    switch (encoding) {                              \
        case CACHE_F16: launch(CACHE_F16); break;    \
        case CACHE_E4M3: launch(CACHE_E4M3); break;  \
        case CACHE_E5M2: launch(CACHE_E5M2); break;  \
        case CACHE_I8: launch(CACHE_I8); break;      \
        default: return static_cast<int32_t>(cudaErrorInvalidValue); \
    }

extern "C" {

int32_t rllm_attention_gather(
    __half* output,
    const void* cache,
    const int32_t* block_table,
    int64_t seq_len,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t block_size,
    int32_t encoding,
    const float* scales,
    cudaStream_t stream) {
    dim3 grid(static_cast<unsigned>((seq_len + block_size - 1) / block_size * num_kv_heads));
#define LAUNCH(E)                                                          \
    gather_cache_kernel<E><<<grid, COPY_THREADS, 0, stream>>>(             \
        output, cache, block_table, seq_len, num_kv_heads, head_dim, block_size, scales)
    DISPATCH_ENCODING(encoding, LAUNCH)
#undef LAUNCH
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t rllm_attention_regroup(
    __half* output,
    const __half* input,
    int64_t tokens,
    int64_t num_q_heads,
    int64_t head_dim,
    float scale,
    int32_t to_grouped,
    cudaStream_t stream) {
    dim3 grid(static_cast<unsigned>(tokens * num_q_heads));
    if (to_grouped) {
        regroup_rows_kernel<true><<<grid, COPY_THREADS, 0, stream>>>(
            output, input, tokens, num_q_heads, head_dim, scale);
    } else {
        regroup_rows_kernel<false><<<grid, COPY_THREADS, 0, stream>>>(
            output, input, tokens, num_q_heads, head_dim, scale);
    }
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t rllm_attention_causal_softmax(
    __half* scores,
    int64_t rows,
    int64_t tokens,
    int64_t seq_len,
    int64_t first_visible,
    cudaStream_t stream) {
    causal_softmax_kernel<<<static_cast<unsigned>(rows), SOFTMAX_THREADS, 0, stream>>>(
        scores, tokens, seq_len, first_visible);
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t rllm_attention_split(
    __half* output,
    float* partials,
    const __half* query,
    const void* key_cache,
    const void* value_cache,
    const int32_t* block_tables,
    const int32_t* items,
    int64_t num_items,
    int64_t num_splits,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t block_size,
    int64_t max_num_blocks_per_seq,
    float scale,
    int32_t encoding,
    const float* k_scales,
    const float* v_scales,
    cudaStream_t stream) {
    // Block sizes outside this range need too much shared memory or too many threads.
    if (block_size < 4 || block_size > SPLIT_THREADS || SPLIT_THREADS % block_size != 0) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    size_t shared = SPLIT_THREADS / block_size * SPLIT_KEYS * sizeof(float);
    dim3 grid(static_cast<unsigned>(num_items * num_q_heads * num_splits));
#define LAUNCH(E)                                                               \
    split_attention_kernel<E><<<grid, SPLIT_THREADS, shared, stream>>>(         \
        partials, query, key_cache, value_cache, block_tables, items, num_splits, \
        num_q_heads, num_kv_heads, head_dim, block_size, max_num_blocks_per_seq, \
        scale, k_scales, v_scales)
    DISPATCH_ENCODING(encoding, LAUNCH)
#undef LAUNCH
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    merge_splits_kernel<<<static_cast<unsigned>(num_items * num_q_heads), SPLIT_THREADS, 0,
                          stream>>>(
        output, partials, items, num_splits, num_q_heads, head_dim);
    return static_cast<int32_t>(cudaGetLastError());
}

}  // extern "C"
