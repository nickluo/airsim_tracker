#ifndef TRT_PRROI_POOLING_KERNEL_H
#define TRT_PRROI_POOLING_KERNEL_H

#include "NvInferRuntime.h"
#include <cuda_runtime.h>

namespace nvinfer1
{
namespace plugin
{

// 声明模板化的核函数启动器
// T: 输入/输出数据类型 (float, half, int8_t)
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
    float feature_scale, // 用于INT8反量化
    float output_scale   // 用于INT8量化
);

} // namespace plugin
} // namespace nvinfer1

#endif // TRT_PRROI_POOLING_KERNEL_H

