cmake_minimum_required(VERSION 3.10)
project(PrRoIPoolingPlugin LANGUAGES CXX CUDA)


set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

set(CMAKE_CUDA_ARCHITECTURES "80;86;87;89;90;100;120")

# Find CUDA and TensorRT
find_package(CUDA REQUIRED)
# find_package(TensorRT REQUIRED)


# Define the plugin library
add_library(prroipoolingplugin SHARED
    prroi_pooling_plugin.cpp
    prroi_pooling_kernel.cu
    vc/checkMacrosPlugin.cpp
    vc/vfcCommon.cpp
    # identity_plugin.cpp
)

# target_link_options(prroipoolingplugin PRIVATE "-Wl,--no-undefined")

message(STATUS "CUDA_INCLUDE_DIRS: ${CUDA_LIBRARIES}")

target_include_directories(prroipoolingplugin PRIVATE
    include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# Link against TensorRT libraries
target_link_directories(prroipoolingplugin PRIVATE
    
)
target_link_libraries(prroipoolingplugin PRIVATE
    /usr/lib/x86_64-linux-gnu/libnvinfer.so
    # /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so
    rt
    # cudart
    ${CUDA_LIBRARIES}
    # nvinfer_vc_plugin_static
    # nvinfer_dispatch_static
    # nvinfer_lean_static
)
# Install the compiled library to a 'lib' directory
install(TARGETS prroipoolingplugin DESTINATION lib)
