#include "identity_plugin.h"
#include <cstring>
#include <cuda_runtime_api.h>
#include <iostream>

namespace nvinfer1::plugin {

static constexpr char const* IDENTITY_PLUGIN_VERSION{"1"};
static constexpr char const* IDENTITY_PLUGIN_NAME{"IdentityPlugin"};

IdentityPlugin::IdentityPlugin() noexcept {}
IdentityPlugin::IdentityPlugin(const IdentityPlugin& other) noexcept {}
IdentityPlugin::~IdentityPlugin() noexcept {}

IPluginCapability* IdentityPlugin::getCapabilityInterface(PluginCapabilityType type) noexcept {
    switch (type) {
        case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
        case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
        case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
    }
    return nullptr;
}

char const* IdentityPlugin::getPluginName() const noexcept { return IDENTITY_PLUGIN_NAME; }
char const* IdentityPlugin::getPluginVersion() const noexcept { return IDENTITY_PLUGIN_VERSION; }
char const* IdentityPlugin::getPluginNamespace() const noexcept { return ""; }

int32_t IdentityPlugin::getNbOutputs() const noexcept { return 1; }

int32_t IdentityPlugin::getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes, int32_t nbInputs) const noexcept {
    outputTypes[0] = inputTypes[0];
    return 0;
}

int32_t IdentityPlugin::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, DimsExprs const* shapeInputs, int32_t nbShapeInputs, DimsExprs* outputs, int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept {
    outputs[0] = inputs[0];
    return 0;
}

bool IdentityPlugin::supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept {
    return inOut[pos].desc.format == TensorFormat::kLINEAR && inOut[pos].desc.type == DataType::kFLOAT;
}

int32_t IdentityPlugin::configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept {
    return 0;
}

size_t IdentityPlugin::getSerializationSize() const noexcept { return 0; }
void IdentityPlugin::serialize(void* buffer) const noexcept {}

int32_t IdentityPlugin::onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept {
    return 0;
}

int32_t IdentityPlugin::enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc, void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept {
    size_t size = 1;
    for (int32_t i = 0; i < inputDesc[0].dims.nbDims; ++i) {
        size *= inputDesc[0].dims.d[i];
    }
    size *= sizeof(float);
    cudaMemcpyAsync(outputs[0], inputs[0], size, cudaMemcpyDeviceToDevice, stream);
    return 0;
}

IPluginV3* IdentityPlugin::clone() noexcept { return new IdentityPlugin(*this); }
void IdentityPlugin::setPluginNamespace(char const* pluginNamespace) noexcept {}

IdentityPluginCreator::IdentityPluginCreator() noexcept 
{
    printf("IdentityPluginCreator::IdentityPluginCreator()\n");

}

const PluginFieldCollection* IdentityPluginCreator::getFieldNames() noexcept {
    static PluginFieldCollection fc{0, nullptr};
    printf("IdentityPluginCreator::getFieldNames()\n");
    return &fc;
}

IPluginV3* IdentityPluginCreator::createPlugin(char const* name, const PluginFieldCollection* fc, TensorRTPhase phase) noexcept {
    printf("IdentityPluginCreator::createPlugin\n");
    return new IdentityPlugin();
}

void IdentityPluginCreator::setPluginNamespace(char const* pluginNamespace) noexcept {}
char const* IdentityPluginCreator::getPluginNamespace() const noexcept { return ""; }

char const *IdentityPluginCreator::getPluginName() const noexcept
{
    printf("IdentityPluginCreator::getPluginName()\n");
    return IDENTITY_PLUGIN_NAME;
}

char const *IdentityPluginCreator::getPluginVersion() const noexcept
{
    printf("IdentityPluginCreator::getPluginVersion()\n");
    return IDENTITY_PLUGIN_VERSION;
}

IPluginV3 *IdentityPlugin::attachToContext(IPluginResourceContext *context) noexcept
{
    printf("IdentityPlugin::attachToContext()\n");
    return clone();
}

PluginFieldCollection const *IdentityPlugin::getFieldsToSerialize() noexcept
{
    static PluginFieldCollection fc{0, nullptr};
    printf("IdentityPlugin::getFieldsToSerialize()\n");
    return &fc;
}

// REGISTER_TENSORRT_PLUGIN(IdentityPluginCreator);

// class PluginRegistrarIdentityPluginCreator
// {
// public:
//     PluginRegistrarIdentityPluginCreator()
//     {
//         auto *reg = getPluginRegistry();
//         bool suc = false;
//         printf("getCreators: %p\n", reg);
//         if (reg) {
//             suc = reg->registerCreator(instance, "");
//         }
//         printf("constr done %d\n", suc);
//         printf("PluginRegistrarIdentityPluginCreator()\n");
        
//     }

// // private:
//     IdentityPluginCreator instance{};
// };

// static PluginRegistrarIdentityPluginCreator pluginRegistrarIdentityPluginCreator {};

// extern "C" TENSORRTAPI IPluginCreatorInterface* const* getCreators(int32_t& nbCreators)
// {
//     nbCreators = 1;
//     printf("getCreators()\n");
//     // static IdentityPluginCreator sRoiAlignCreator;
//     // static IPluginCreatorInterface* const kPLUGIN_CREATOR_LIST[] = {&sRoiAlignCreator};
//     static IPluginCreatorInterface* const kPLUGIN_CREATOR_LIST[] = {nullptr};
//     // // auto *reg = getPluginRegistry();
//     // // printf("getCreators: %p\n", reg);
//     // // if (reg) {
//     // //     reg->registerCreator(sRoiAlignCreator, "");
//     // // }
//     // printf("getCreators()\n");
//     return kPLUGIN_CREATOR_LIST;
//     // return nullptr;
// }

}

