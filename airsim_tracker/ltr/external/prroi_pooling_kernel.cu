#include "prroi_pooling_kernel.cuh"
#include <cuda_fp16.h>
#include <cstdio>

namespace nvinfer1
{
namespace plugin
{

#define CUDA_KERNEL_LOOP(i, n) \
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; \
        i < (n); \
        i += blockDim.x * gridDim.x)

// --- 类型转换工具函数 ---

// 将任意类型T转换为float进行计算
template <typename T>
__device__ inline float T_to_float(T val, float scale) {
    return static_cast<float>(val) * scale;
}

template <>
__device__ inline float T_to_float<half>(half val, float scale) {
    return __half2float(val) * scale;
}

// 将计算结果float转换回目标类型U
template <typename U>
__device__ inline U float_to_U(float val, float scale) {
    // 使用roundf确保四舍五入，对INT8尤其重要
    return static_cast<U>(roundf(val / scale));
}

template <>
__device__ inline half float_to_U<half>(float val, float scale) {
    return __float2half(val / scale);
}


// --- 模板化的设备端核函数 ---

template <typename T>
__device__ static float prRoIPoolingGetData(const T* data, const int h, const int w, const int height, const int width, float scale)
{
    bool overflow = (h < 0) || (w < 0) || (h >= height) || (w >= width);
    T val = overflow ? T(0) : data[h * width + w];
    return T_to_float(val, scale);
}

__device__ static float prRoIPoolingGetCoeff(float dh, float dw){
    dw = dw > 0 ? dw : -dw;
    dh = dh > 0 ? dh : -dh;
    return (1.0f - dh) * (1.0f - dw);
}

template <typename T>
__device__ static float prRoIPoolingMatCalculation(const T* this_data, const int s_h, const int s_w, const int e_h, const int e_w,
        const float y0, const float x0, const float y1, const float x1, const int h0, const int w0, float scale)
{
    float alpha, beta, lim_alpha, lim_beta, tmp;
    float sum_out = 0;

    alpha = x0 - float(s_w);
    beta = y0 - float(s_h);
    lim_alpha = x1 - float(s_w);
    lim_beta = y1 - float(s_h);
    tmp = (lim_alpha - 0.5f * lim_alpha * lim_alpha - alpha + 0.5f * alpha * alpha)
        * (lim_beta - 0.5f * lim_beta * lim_beta - beta + 0.5f * beta * beta);
    sum_out += prRoIPoolingGetData(this_data, s_h, s_w, h0, w0, scale) * tmp;

    alpha = float(e_w) - x1;
    lim_alpha = float(e_w) - x0;
    tmp = (lim_alpha - 0.5f * lim_alpha * lim_alpha - alpha + 0.5f * alpha * alpha)
        * (lim_beta - 0.5f * lim_beta * lim_beta - beta + 0.5f * beta * beta);
    sum_out += prRoIPoolingGetData(this_data, s_h, e_w, h0, w0, scale) * tmp;

    alpha = x0 - float(s_w);
    beta = float(e_h) - y1;
    lim_alpha = x1 - float(s_w);
    lim_beta = float(e_h) - y0;
    tmp = (lim_alpha - 0.5f * lim_alpha * lim_alpha - alpha + 0.5f * alpha * alpha)
        * (lim_beta - 0.5f * lim_beta * lim_beta - beta + 0.5f * beta * beta);
    sum_out += prRoIPoolingGetData(this_data, e_h, s_w, h0, w0, scale) * tmp;

    alpha = float(e_w) - x1;
    lim_alpha = float(e_w) - x0;
    tmp = (lim_alpha - 0.5f * lim_alpha * lim_alpha - alpha + 0.5f * alpha * alpha)
        * (lim_beta - 0.5f * lim_beta * lim_beta - beta + 0.5f * beta * beta);
    sum_out += prRoIPoolingGetData(this_data, e_h, e_w, h0, w0, scale) * tmp;

    return sum_out;
}


template <typename T>
__global__ void prRoIPoolingForwardKernel(
    const int nthreads,
    const T* bottom_data,
    const float* bottom_rois,
    T* top_data,
    const int channels,
    const int height,
    const int width,
    const int pooled_height,
    const int pooled_width,
    const float spatial_scale,
    const float feature_scale,
    const float output_scale)
{
    CUDA_KERNEL_LOOP(index, nthreads) {
        int pw = index % pooled_width;
        int ph = (index / pooled_width) % pooled_height;
        int c = (index / pooled_width / pooled_height) % channels;
        int n = index / pooled_width / pooled_height / channels;

        const float* current_roi = bottom_rois + n * 5;
        int roi_batch_ind = static_cast<int>(current_roi[0]);

        float roi_start_w = current_roi[1] * spatial_scale;
        float roi_start_h = current_roi[2] * spatial_scale;
        float roi_end_w = current_roi[3] * spatial_scale;
        float roi_end_h = current_roi[4] * spatial_scale;

        float roi_width = fmaxf(roi_end_w - roi_start_w, 0.f);
        float roi_height = fmaxf(roi_end_h - roi_start_h, 0.f);
        float bin_size_h = roi_height / static_cast<float>(pooled_height);
        float bin_size_w = roi_width / static_cast<float>(pooled_width);

        const T* this_data = bottom_data + (roi_batch_ind * channels + c) * height * width;
        
        float win_start_w = roi_start_w + bin_size_w * pw;
        float win_start_h = roi_start_h + bin_size_h * ph;
        float win_end_w = win_start_w + bin_size_w;
        float win_end_h = win_start_h + bin_size_h;

        float win_size = fmaxf(0.f, bin_size_w * bin_size_h);
        if (win_size == 0.f) {
            top_data[index] = T(0);
            continue;
        }

        float sum_out = 0.f;

        int s_w = floorf(win_start_w);
        int e_w = ceilf(win_end_w);
        int s_h = floorf(win_start_h);
        int e_h = ceilf(win_end_h);

        for (int w_iter = s_w; w_iter < e_w; ++w_iter) {
            for (int h_iter = s_h; h_iter < e_h; ++h_iter) {
                sum_out += prRoIPoolingMatCalculation(this_data, h_iter, w_iter, h_iter + 1, w_iter + 1,
                    fmaxf(win_start_h, float(h_iter)), fmaxf(win_start_w, float(w_iter)),
                    fminf(win_end_h, float(h_iter) + 1.0f), fminf(win_end_w, float(w_iter + 1.0f)),
                    height, width, feature_scale);
            }
        }
        
        float final_val = sum_out / win_size;
        top_data[index] = float_to_U<T>(final_val, output_scale);
    }
}


// --- 模板化的启动器 ---
template <typename T>
int32_t prroiPoolingInference(
    cudaStream_t stream,
    const T* features,
    const float* rois,
    T* out,
    int32_t num_rois,
    int32_t channels,
    int32_t height,
    int32_t width,
    int32_t pooled_height,
    int32_t pooled_width,
    float spatial_scale,
    float feature_scale,
    float output_scale)
{
    const int top_count = num_rois * channels * pooled_height * pooled_width;
    if (top_count == 0) {
        return 0; // 没有工作需要做
    }

    const int thread_count = 512;
    const int block_count = (top_count + thread_count - 1) / thread_count;

    prRoIPoolingForwardKernel<T><<<block_count, thread_count, 0, stream>>>(
        top_count, features, rois, out,
        channels, height, width,
        pooled_height, pooled_width, spatial_scale,
        feature_scale, output_scale
    );
    
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// --- 显式模板实例化 ---
// 确保编译器为这些类型生成代码
template int32_t prroiPoolingInference<float>(cudaStream_t, const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, float);
template int32_t prroiPoolingInference<half>(cudaStream_t, const half*, const float*, half*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, float);
template int32_t prroiPoolingInference<int8_t>(cudaStream_t, const int8_t*, const float*, int8_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, float);

} // namespace plugin
} // namespace nvinfer1
