#pragma once
#include <NvInferRuntime.h>
#include <NvInferPlugin.h>
#include <NvInfer.h>
#include <string>
#include <vector>
#include <cstdint>
#include <cuda_runtime.h>

namespace nvinfer1::plugin {

class IdentityPlugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
    IdentityPlugin() noexcept;
    IdentityPlugin(const IdentityPlugin& other) noexcept;
    ~IdentityPlugin() noexcept override;

    // IPluginV3 methods
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override;

    // IPluginV3OneCore methods
    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    char const* getPluginNamespace() const noexcept override;

    // IPluginV3OneBuild methods
    int32_t getNbOutputs() const noexcept override;
    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes, int32_t nbInputs) const noexcept override;
    int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, DimsExprs const* shapeInputs, int32_t nbShapeInputs, DimsExprs* outputs, int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override;
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override;

    // IPluginV3OneRuntime methods
    size_t getSerializationSize() const noexcept;
    void serialize(void* buffer) const noexcept;
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override;
    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc, void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override;

    IPluginV3* clone() noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept;
    IPluginV3* attachToContext(IPluginResourceContext* context) noexcept override;
    PluginFieldCollection const* getFieldsToSerialize() noexcept override;
};

class IdentityPluginCreator : public IPluginCreatorV3One {
public:
    IdentityPluginCreator() noexcept;
    ~IdentityPluginCreator() noexcept override = default;

    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    char const* getPluginNamespace() const noexcept override;

    const PluginFieldCollection* getFieldNames() noexcept override;
    IPluginV3* createPlugin(char const* name, const PluginFieldCollection* fc, TensorRTPhase phase) noexcept override;

    void setPluginNamespace(char const* pluginNamespace) noexcept;
};

} // namespace nvinfer1::plugin