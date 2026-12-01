#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#ifdef _WIN32
#define DSP_EXPORT extern "C" __declspec(dllexport)
#else
#define DSP_EXPORT extern "C"
#endif

__inline__ __device__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void mean_spec_kernel(const float* __restrict__ mag, float* __restrict__ mean_out, int F, int T) {
    int f = blockIdx.x;
    if (f >= F) return;

    __shared__ float shared_warps[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    const float* row = mag + (size_t)f * T;
    float sum = 0.0f;

    uintptr_t addr = reinterpret_cast<uintptr_t>(row);
    int misalign_bytes = addr & 15;
    int head = (misalign_bytes == 0) ? 0 : ((16 - misalign_bytes) / sizeof(float));
    if (head > T) head = T;

    for (int t = tid; t < head; t += blockDim.x) {
        sum += row[t];
    }

    int rem = T - head;
    int vec_len = rem / 4;
    const float4* row_vec = reinterpret_cast<const float4*>(row + head);

    for (int i = tid; i < vec_len; i += blockDim.x) {
        float4 v = row_vec[i];
        sum += v.x + v.y + v.z + v.w;
    }

    int tail_start = head + vec_len * 4;
    for (int t = tail_start + tid; t < T; t += blockDim.x) {
        sum += row[t];
    }

    sum = warpReduceSum(sum);

    if (lane == 0) {
        shared_warps[warp_id] = sum;
    }
    __syncthreads();

    sum = (tid < (blockDim.x / 32)) ? shared_warps[lane] : 0.0f;
    if (warp_id == 0) {
        sum = warpReduceSum(sum);
    }

    if (tid == 0) {
        float mean_amp = sum / T;
        mean_out[f] = 20.0f * log10f(fmaxf(mean_amp, 1e-10f));
    }
}

DSP_EXPORT void run_mean_spec(const float* mag, float* out, int F, int T) {
    int threads = 512;
    int blocks = F;
    mean_spec_kernel<<<blocks, threads>>>(mag, out, F, T);
}
