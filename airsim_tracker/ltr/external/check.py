import tensorrt as trt
import os
import ctypes

# 建议将日志级别设置为 WARNING 或 ERROR，除非你需要海量的调试信息
TRT_LOGGER = trt.Logger(trt.Logger.WARNING) 
# builder = trt.Builder(TRT_LOGGER)
# 获取 plugin registry 的单例对象
trt.init_libnvinfer_plugins(TRT_LOGGER, "")
registry = trt.get_plugin_registry()

plugin_path = "./build0/libprroipoolingplugin.so"

print(f"TensorRT version: {trt.__version__}")
print(f"Plugin path: {plugin_path}, exists: {os.path.exists(plugin_path)}")

if not os.path.exists(plugin_path):
    print("Error: Plugin file does not exist")
else:
    success = registry.load_library(plugin_path)
    
    if not success:
        print("❌ TensorRT load_library failed. The library was found by ctypes but could not be loaded by TensorRT.")
        print("   This might indicate a C++/Python ABI incompatibility or a version mismatch with TensorRT libraries.")
        exit()
    
    print("✅ TensorRT load_library successful.")
    
    # creator_test = registry.get_creator("IdentityPlugin", "1", "")
    # print(f'IdentityPlugin {creator_test is not None}')  # 应打印True
    # creator_test = registry.get_creator("PrRoIPooling", "2", "")
    # print(f'PrRoIPooling {creator_test is not None}')  # 应打印True

    # 3. 查找你的插件
    plugin_name_to_find = "PrRoIPooling" # <-- 确保这是你在 C++ 中注册的插件的确切名称
    # plugin_version = "1" # <-- 确保这是你的插件版本
    
    creator_list = registry.all_creators
    print(f"\n--- Checking {len(creator_list)} registered plugins ---")
    plugin_found = False
    for creator in creator_list:
        # 打印出所有找到的插件，方便你核对名称
        # print(f"Found plugin: '{creator.name}' version: '{creator.plugin_version}'")
        if creator.name == plugin_name_to_find:
            plugin_found = True
            print(f"🎉 Successfully found creator for '{plugin_name_to_find}'!")

    if not plugin_found:
        print(f"\n❌ Plugin '{plugin_name_to_find}' not found in the registry.")
        print("   Please check the 'plugin_name_to_find' variable and the plugin's C++ implementation.")