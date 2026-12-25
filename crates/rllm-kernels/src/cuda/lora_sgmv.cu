#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>

// Slot-major LoRA shrink: z[t,r] = A[slot[t],r,:] dot x[t,:].
__global__ void lora_shrink_kernel(
    const half* x, const half* a, const uint32_t* slots, half* z,
    int64_t m, int64_t in_features, int64_t rank) {
    int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = m * rank;
    if (index >= total) return;
    int64_t token = index / rank;
    int64_t r = index - token * rank;
    uint32_t slot = slots[token];
    float acc = 0.0f;
    if (slot != UINT_MAX) {
        const half* a_row = a + (static_cast<int64_t>(slot) * rank + r) * in_features;
        const half* x_row = x + token * in_features;
        for (int64_t i = 0; i < in_features; ++i) {
            acc += __half2float(a_row[i]) * __half2float(x_row[i]);
        }
    }
    z[index] = __float2half(acc);
}

// Slot-major LoRA expand: out[t,o] += B[slot[t],o,:] dot z[t,:].
__global__ void lora_expand_kernel(
    const half* z, const half* b, const uint32_t* slots, half* out,
    int64_t m, int64_t out_features, int64_t rank) {
    int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = m * out_features;
    if (index >= total) return;
    int64_t token = index / out_features;
    int64_t o = index - token * out_features;
    uint32_t slot = slots[token];
    float acc = 0.0f;
    if (slot != UINT_MAX) {
        const half* b_row = b + (static_cast<int64_t>(slot) * out_features + o) * rank;
        const half* z_row = z + token * rank;
        for (int64_t r = 0; r < rank; ++r) {
            acc += __half2float(b_row[r]) * __half2float(z_row[r]);
        }
    }
    out[index] = __float2half(acc);
}

extern "C" int32_t rllm_lora_shrink_f16(
    const uint16_t* x, const uint16_t* a, const uint32_t* slots, uint16_t* z,
    int64_t m, int64_t in_features, int64_t rank, uintptr_t stream) {
    if (m <= 0 || in_features <= 0 || rank <= 0) return 1;
    int64_t total = m * rank;
    lora_shrink_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const half*>(x), reinterpret_cast<const half*>(a), slots,
            reinterpret_cast<half*>(z), m, in_features, rank);
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t rllm_lora_expand_f16(
    const uint16_t* z, const uint16_t* b, const uint32_t* slots, uint16_t* out,
    int64_t m, int64_t out_features, int64_t rank, uintptr_t stream) {
    if (m <= 0 || out_features <= 0 || rank <= 0) return 1;
    int64_t total = m * out_features;
    lora_expand_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const half*>(z), reinterpret_cast<const half*>(b), slots,
            reinterpret_cast<half*>(out), m, out_features, rank);
    return static_cast<int32_t>(cudaGetLastError());
}
