import os
import subprocess
import tensorrt as trt
import numpy as np
import ctypes

# --- 配置 ---
PLUGIN_LIBRARY_PATH = "build/libprroipoolingplugin.so"
ONNX_MODEL_PATH = "prroi_model.onnx"
ENGINE_PATH = "prroi_engine.trt"
# 将日志级别提高到INFO，以便看到更多加载信息
TRT_LOGGER = trt.Logger(trt.Logger.INFO) 

def build_plugin():
    """Builds the TensorRT plugin using CMake."""
    print("--- Building TensorRT plugin ---")
    
    # Create build directory
    build_dir = "build"
    if not os.path.exists(build_dir):
        os.makedirs(build_dir)
        
    # Run CMake and Make
    try:
        print("Running CMake...")
        subprocess.check_call(["cmake", ".."], cwd=build_dir)
        print("Running Make...")
        subprocess.check_call(["make"], cwd=build_dir)
        print("Plugin built successfully.")
    except subprocess.CalledProcessError as e:
        print(f"Error building plugin: {e}")
        exit(1)

def export_onnx_model():
    """Exports the PyTorch model to ONNX."""
    print("\n--- Exporting ONNX model ---")
    try:
        subprocess.check_call(["python3", "export_onnx.py"])
    except subprocess.CalledProcessError as e:
        print(f"Error exporting ONNX model: {e}")
        exit(1)

def build_engine():
    """Builds the TensorRT engine from the ONNX model."""
    print("\n--- Building TensorRT engine ---")
    
    # 1. 加载自定义插件库
    if not os.path.exists(PLUGIN_LIBRARY_PATH):
        print(f"Plugin library not found at: {PLUGIN_LIBRARY_PATH}")
        exit(1)
    
    print(f"Attempted to load plugin library from: {PLUGIN_LIBRARY_PATH}")

    # --- 验证插件加载 ---
    # 2. 获取插件注册表并检查我们的插件是否在其中
    # 检查 ctypes 加载
    # try:
    #     ctypes.CDLL(PLUGIN_LIBRARY_PATH, ctypes.RTLD_GLOBAL)
    #     print("ctypes load successful")
    # except OSError as e:
    #     print(f"ctypes load error: {e}")

    registry = trt.get_plugin_registry()
    registry.load_library(PLUGIN_LIBRARY_PATH)
    # creator_test = registry.get_creator("PrRoIPooling", "2", "")
    # print(f'PrRoIPooling {creator_test is not None}')  # 应打印True
    creator_list = registry.all_creators
    plugin_found = False
    # print(f"\n--- Checking for registered plugins --- {len(creator_list)} plugins found:")
    for creator in creator_list:
        # print(f"Found plugin: {creator.name} version: {creator.plugin_version}")
        if creator.name == "PrRoIPooling":
            plugin_found = True

    trt.init_libnvinfer_plugins(TRT_LOGGER, "")
    print("--- Finished checking ---")

    if not plugin_found:
        print("\nERROR: PrRoIPooling plugin creator was NOT found in the registry.")
        exit(1)
    
    print("\nSUCCESS: PrRoIPooling plugin creator was found in the registry.\n")
    # --- 验证结束 ---


    # 3. 继续构建引擎
    builder = trt.Builder(TRT_LOGGER)
    registry = builder.get_plugin_registry()
    registry.load_library(PLUGIN_LIBRARY_PATH)
    creator_list = registry.all_creators
    print(f"\n--- Checking for registered plugins --- {len(creator_list)} plugins found:")
    for creator in creator_list:
        print(f"Found plugin: {creator.name} version: {creator.plugin_version} namespace: {creator.plugin_namespace}")
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Parse the ONNX model
    with open(ONNX_MODEL_PATH, "rb") as model:
        if not parser.parse(model.read()):
            print("ERROR: Failed to parse the ONNX file.")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None

    print(f"Completed parsing of ONNX file {ONNX_MODEL_PATH}")

    # Build the engine
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30) # 1GB

    # For dynamic shapes, we need to set optimization profiles
    profile = builder.create_optimization_profile()
    # Profile for features: (batch, channels, height, width)
    profile.set_shape("features", (1, 3, 100, 100), (1, 3, 300, 300), (4, 3, 500, 500))
    # Profile for rois: (num_rois, 5)
    profile.set_shape("rois", (1, 5), (10, 5), (100, 5))
    config.add_optimization_profile(profile)

    print("Building engine... This may take a while.")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("Failed to build engine.")
        return

    # Save the engine to a file
    with open(ENGINE_PATH, "wb") as f:
        f.write(serialized_engine)
        
    print(f"Engine saved to {ENGINE_PATH}")

def main():
    build_plugin()
    export_onnx_model()
    build_engine()
    print("\nIntegration complete. You can now use the TensorRT engine for inference.")

if __name__ == "__main__":
    main()
