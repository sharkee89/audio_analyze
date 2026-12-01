#include <cuda_runtime.h>
#include <math.h>

#ifdef _WIN32
#define DSP_EXPORT extern "C" __declspec(dllexport)
#else
#define DSP_EXPORT extern "C"
#endif

__global__ void temporal_metrics_kernel(const float* __restrict__ mag, float* __restrict__ rms_out, float* __restrict__ cent_out, float* __restrict__ flux_out, int F, int T, float df) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;

  float sum_sq = 0.0f;
  float sum_mag = 0.0f;
  float weighted_frequency_sum = 0.0f;
  float flux_sum = 0.0f;

  for (int f = 0; f < F; ++f) {
    int idx = f * T + t;
    float m = mag[idx];
    sum_sq += m * m;
    sum_mag += m;
    weighted_frequency_sum += m * (f * df);
    if (t > 0) {
      float m_prev = mag[idx - 1];
      flux_sum += fmaxf(m - m_prev, 0.0f);
    } 
  }

  rms_out[t] = sqrtf(sum_sq / F);
  cent_out[t] = weighted_frequency_sum / fmaxf(sum_mag, 1e-10f);
  flux_out[t] = flux_sum;
}

DSP_EXPORT void run_temporal_metrics(const float* mag, float* rms_out, float* cent_out, float* flux_out, int F, int T, float df) {
    int threads = 256;
    int blocks = (T + threads - 1) / threads;
    temporal_metrics_kernel<<<blocks, threads>>>(mag, rms_out, cent_out, flux_out, F, T, df);
}
