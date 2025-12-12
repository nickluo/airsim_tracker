#include "prroi_pooling_plugin.h"
#include "common/templates.h"
#include <cstring>

using namespace nvinfer1;
using namespace plugin;

// --- Plugin Implementation ---

constexpr const char* PRROI_POOLING_PLUGIN_NAME{"PrRoIPooling"};
constexpr const char* PRROI_POOLING_PLUGIN_VERSION{"2"};

PrRoIPoolingPlugin::PrRoIPoolingPlugin(int pooledHeight, int pooledWidth, float spatialScale, nvinfer1::DataType type)
    : mPooledHeight(pooledHeight)
    , mPooledWidth(pooledWidth)
    , mSpatialScale(spatialScale)
    , mType(type)
{
}

PrRoIPoolingPlugin::PrRoIPoolingPlugin(const void* data, size_t length)
{
    auto const* d = static_cast<char const*>(data);
    auto const* a = d;
    mPooledHeight = read<int>(d);
    mPooledWidth = read<int>(d);
    mSpatialScale = read<float>(d);
    mType = read<DataType>(d); // 反序列化时读取数据类型
    PLUGIN_VALIDATE(d == a + length);
}

char const* PrRoIPoolingPlugin::getPluginName() const noexcept
{
    return PRROI_POOLING_PLUGIN_NAME;
}

char const* PrRoIPoolingPlugin::getPluginVersion() const noexcept
{
    return PRROI_POOLING_PLUGIN_VERSION;
}

IPluginV3* PrRoIPoolingPlugin::clone() noexcept
{
    try
    {
        auto plugin = std::make_unique<PrRoIPoolingPlugin>(mPooledHeight, mPooledWidth, mSpatialScale, mType);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin.release();
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

IPluginCapability* PrRoIPoolingPlugin::getCapabilityInterface(PluginCapabilityType type) noexcept
{
    try
    {
        if (type == PluginCapabilityType::kBUILD)
        {
            return static_cast<IPluginV3OneBuild*>(this);
        }
        if (type == PluginCapabilityType::kRUNTIME)
        {
            return static_cast<IPluginV3OneRuntime*>(this);
        }
        PLUGIN_ASSERT(type == PluginCapabilityType::kCORE);
        return static_cast<IPluginV3OneCore*>(this);
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void PrRoIPoolingPlugin::setPluginNamespace(char const* libNamespace) noexcept
{
    try
    {
        PLUGIN_VALIDATE(libNamespace != nullptr);
        mNamespace = libNamespace;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
}

char const* PrRoIPoolingPlugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

// --- IPluginV3OneCore Methods ---

int32_t PrRoIPoolingPlugin::getNbOutputs() const noexcept
{
    return 1;
}

int32_t PrRoIPoolingPlugin::getOutputDataTypes(
    DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes, int32_t nbInputs) const noexcept
{
    try
    {
        PLUGIN_VALIDATE(nbInputs == 2);
        PLUGIN_VALIDATE(nbOutputs == 1);
        PLUGIN_VALIDATE(outputTypes != nullptr);
        // 输出类型与第一个输入（features）的类型一致
        outputTypes[0] = inputTypes[0];
        return STATUS_SUCCESS;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return STATUS_FAILURE;
}

// --- IPluginV3OneBuild Methods ---

int32_t PrRoIPoolingPlugin::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
    DimsExprs const* shapeInputs, int32_t nbShapeInputs, DimsExprs* outputs, int32_t nbOutputs,
    IExprBuilder& exprBuilder) noexcept
{
    try
    {
        PLUGIN_VALIDATE(nbOutputs == 1);
        PLUGIN_VALIDATE(outputs != nullptr);
        PLUGIN_VALIDATE(nbInputs == 2);
        PLUGIN_VALIDATE(inputs[0].nbDims == 4); // features: [N, C, H, W]
        PLUGIN_VALIDATE(inputs[1].nbDims == 2); // rois: [num_rois, 5]

        outputs[0].nbDims = 4;
        outputs[0].d[0] = inputs[1].d[0]; // num_rois
        outputs[0].d[1] = inputs[0].d[1]; // C
        outputs[0].d[2] = exprBuilder.constant(mPooledHeight);
        outputs[0].d[3] = exprBuilder.constant(mPooledWidth);

        return STATUS_SUCCESS;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return STATUS_FAILURE;
}

bool PrRoIPoolingPlugin::supportsFormatCombination(
    int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    try
    {
        PLUGIN_VALIDATE(0 <= pos && pos < 3);
        auto const& desc = inOut[pos].desc;
        if (desc.format != PluginFormat::kLINEAR)
        {
            return false;
        }

        if (pos == 0) // features
        {
            return (desc.type == DataType::kFLOAT || desc.type == DataType::kHALF || desc.type == DataType::kINT8);
        }
        if (pos == 1) // rois
        {
            // RoIs 必须是 FP32 以保证精度
            return desc.type == DataType::kFLOAT;
        }
        if (pos == 2) // output
        {
            // 输出类型必须和 features 输入类型一致
            return desc.type == inOut[0].desc.type;
        }
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return false;
}

int32_t PrRoIPoolingPlugin::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    try
    {
        PLUGIN_VALIDATE(nbInputs == 2);
        PLUGIN_VALIDATE(nbOutputs == 1);
        mType = in[0].desc.type; // 存储所选的数据类型
    }
    catch (std::exception const& e)
    {
        caughtError(e);
        return STATUS_FAILURE;
    }
    return STATUS_SUCCESS;
}

size_t PrRoIPoolingPlugin::getWorkspaceSize(
    DynamicPluginTensorDesc const* inputs, int32_t nbInputs, DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept
{
    return 0;
}

// --- IPluginV3OneRuntime Methods ---

int32_t PrRoIPoolingPlugin::onShapeChange(
    PluginTensorDesc const* inputs, int32_t nbInputs, PluginTensorDesc const* outputs, int32_t nbOutputs) noexcept
{
    // This plugin does not need to adapt to shape changes at runtime.
    // All necessary information is handled during build time or available in the enqueue call.
    return STATUS_SUCCESS;
}

int32_t PrRoIPoolingPlugin::enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
    void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    try
    {
        const int num_rois = inputDesc[1].dims.d[0];
        const int channels = inputDesc[0].dims.d[1];
        const int height = inputDesc[0].dims.d[2];
        const int width = inputDesc[0].dims.d[3];

        const float* rois = static_cast<const float*>(inputs[1]);
        
        // 根据存储的类型分发到不同的核函数
        switch (mType)
        {
            case DataType::kFLOAT:
            {
                const float* features = static_cast<const float*>(inputs[0]);
                float* out = static_cast<float*>(outputs[0]);
                return prroiPoolingInference<float>(stream, features, rois, out, num_rois, channels, height, width, mPooledHeight, mPooledWidth, mSpatialScale, 1.f, 1.f);
            }
            case DataType::kHALF:
            {
                const half* features = static_cast<const half*>(inputs[0]);
                half* out = static_cast<half*>(outputs[0]);
                return prroiPoolingInference<half>(stream, features, rois, out, num_rois, channels, height, width, mPooledHeight, mPooledWidth, mSpatialScale, 1.f, 1.f);
            }
            case DataType::kINT8:
            {
                const int8_t* features = static_cast<const int8_t*>(inputs[0]);
                int8_t* out = static_cast<int8_t*>(outputs[0]);
                const float feature_scale = inputDesc[0].scale;
                const float output_scale = 1.f / outputDesc[0].scale;
                return prroiPoolingInference<int8_t>(stream, features, rois, out, num_rois, channels, height, width, mPooledHeight, mPooledWidth, mSpatialScale, feature_scale, output_scale);
            }
            default:
                return STATUS_FAILURE;
        }
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return STATUS_FAILURE;
}

IPluginV3* PrRoIPoolingPlugin::attachToContext(IPluginResourceContext* context) noexcept
{
    return clone();
}

PluginFieldCollection const* PrRoIPoolingPlugin::getFieldsToSerialize() noexcept
{
    try
    {
        mDataToSerialize.clear();
        mDataToSerialize.emplace_back(PluginField("pooled_height", &mPooledHeight, PluginFieldType::kINT32, 1));
        mDataToSerialize.emplace_back(PluginField("pooled_width", &mPooledWidth, PluginFieldType::kINT32, 1));
        mDataToSerialize.emplace_back(PluginField("spatial_scale", &mSpatialScale, PluginFieldType::kFLOAT32, 1));
        mDataToSerialize.emplace_back(PluginField("type_id", &mType, PluginFieldType::kINT32, 1)); // 序列化数据类型

        mFCToSerialize.nbFields = mDataToSerialize.size();
        mFCToSerialize.fields = mDataToSerialize.data();
        return &mFCToSerialize;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

// --- Plugin Creator Implementation ---

PrRoIPoolingPluginCreator::PrRoIPoolingPluginCreator()
{
    mNamespace = "mydomain";
    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(PluginField("pooled_height", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("pooled_width", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("spatial_scale", nullptr, PluginFieldType::kFLOAT32, 1));
    // mPluginAttributes.emplace_back(PluginField("type_id", nullptr, PluginFieldType::kINT32, 1));
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* PrRoIPoolingPluginCreator::getPluginName() const noexcept
{
    return PRROI_POOLING_PLUGIN_NAME;
}

char const* PrRoIPoolingPluginCreator::getPluginVersion() const noexcept
{
    return PRROI_POOLING_PLUGIN_VERSION;
}

PluginFieldCollection const* PrRoIPoolingPluginCreator::getFieldNames() noexcept
{
    return &mFC;
}

IPluginV3* PrRoIPoolingPluginCreator::createPlugin(char const* name, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept
{
    try
    {
        PLUGIN_VALIDATE(fc != nullptr);
        int pooledHeight = 0;
        int pooledWidth = 0;
        float spatialScale = 0.0f;
        // DataType type = DataType::kFLOAT; 

        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            std::string_view const fieldName{field.name};

            if (fieldName == "pooled_height") {
                pooledHeight = *static_cast<int32_t const*>(field.data);
            } else if (fieldName == "pooled_width") {
                pooledWidth = *static_cast<int32_t const*>(field.data);
            } else if (fieldName == "spatial_scale") {
                spatialScale = *static_cast<float const*>(field.data);
            } 
            // else if (fieldName == "type_id") { // Read the type_id
            //     type = *static_cast<DataType const*>(field.data);
            // }
        }
        
        // Use a constructor that sets the type
        auto plugin = std::make_unique<PrRoIPoolingPlugin>(pooledHeight, pooledWidth, spatialScale);  // type defaults to kFLOAT
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin.release();
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void PrRoIPoolingPluginCreator::setPluginNamespace(char const* pluginNamespace) noexcept
{
    try
    {
        PLUGIN_VALIDATE(pluginNamespace != nullptr);
        mNamespace = pluginNamespace;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
}

char const* PrRoIPoolingPluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}


