#ifndef TRT_PRROI_POOLING_PLUGIN_H
#define TRT_PRROI_POOLING_PLUGIN_H

#include "NvInferRuntime.h"
#include "common/plugin.h"
#include "prroi_pooling_kernel.cuh" // 引用新的核函数头文件
#include <string>
#include <vector>

namespace nvinfer1
{
namespace plugin
{

class PrRoIPoolingPlugin final : public IPluginV3,
                                 public IPluginV3OneCore,
                                 public IPluginV3OneBuild,
                                 public IPluginV3OneRuntime
{
public:
    PrRoIPoolingPlugin(int pooledHeight, int pooledWidth, float spatialScale, nvinfer1::DataType type = nvinfer1::DataType::kFLOAT);
    PrRoIPoolingPlugin(const void* data, size_t length);
    PrRoIPoolingPlugin() = delete;

    // IPluginV3 methods
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override;
    IPluginV3* clone() noexcept override;

    // IPluginV3OneCore methods
    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    char const* getPluginNamespace() const noexcept override;
    void setPluginNamespace(char const* libNamespace) noexcept;
    

    // IPluginV3OneBuild methods
    int32_t getNbOutputs() const noexcept override;
    int32_t getOutputDataTypes(
        DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes, int32_t nbInputs) const noexcept override;
    int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, DimsExprs const* shapeInputs,
        int32_t nbShapeInputs, DimsExprs* outputs, int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(
        int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override;
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out,
        int32_t nbOutputs) noexcept override;
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
        DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept override;

    // IPluginV3OneRuntime methods
    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc, void const* const* inputs,
        void* const* outputs, void* workspace, cudaStream_t stream) noexcept override;
    IPluginV3* attachToContext(IPluginResourceContext* context) noexcept override;
    PluginFieldCollection const* getFieldsToSerialize() noexcept override;
    int32_t onShapeChange(
        PluginTensorDesc const* inputs, int32_t nbInputs, PluginTensorDesc const* outputs, int32_t nbOutputs) noexcept override;


private:
    int mPooledHeight;
    int mPooledWidth;
    float mSpatialScale;
    DataType mType; // 存储当前的数据类型
    std::string mNamespace;

    PluginFieldCollection mFCToSerialize;
    std::vector<PluginField> mDataToSerialize;
};

class PrRoIPoolingPluginCreator : public IPluginCreatorV3One
{
public:
    PrRoIPoolingPluginCreator();

    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    PluginFieldCollection const* getFieldNames() noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept;
    char const* getPluginNamespace() const noexcept override;
    IPluginV3* createPlugin(char const* name, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override;

private:
    PluginFieldCollection mFC;
    std::vector<PluginField> mPluginAttributes;
    std::string mNamespace;
};

} // namespace plugin
} // namespace nvinfer1

#endif // TRT_PRROI_POOLING_PLUGIN_H
