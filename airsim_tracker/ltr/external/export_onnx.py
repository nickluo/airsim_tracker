import torch
import torch.nn as nn
from torch.onnx import register_custom_op_symbolic

# Import the original PreciseRoIPooling functional interface
# Make sure the 'vacancy' directory is in your Python path
from PreciseRoIPooling.pytorch.prroi_pool.functional import prroi_pool2d

# --- ONNX Export Setup ---
# The namespace and op name must match what the TensorRT plugin expects.
PLUGIN_NAMESPACE = "mydomain"
PLUGIN_OP_NAME = "PrRoIPooling"
PLUGIN_OP_VERSION = "2"

def prroi_pooling_symbolic(g, features, rois, pooled_height, pooled_width, spatial_scale):
    """
    定义自定义ONNX操作的符号函数。
    """
    # 在操作名前加上命名空间前缀
    return g.op(
        f"{PLUGIN_NAMESPACE}::{PLUGIN_OP_NAME}",
        # PLUGIN_OP_NAME,
        features,
        rois,
        pooled_height_i=pooled_height,
        pooled_width_i=pooled_width,
        spatial_scale_f=spatial_scale,
        plugin_version_s=PLUGIN_OP_VERSION,
        plugin_namespace_s=PLUGIN_NAMESPACE
    )

class PrRoIPoolingOnnxWrapper(torch.autograd.Function):
    """
    A wrapper to make it easier to register the symbolic function.
    """
    @staticmethod
    def forward(ctx, features, rois, pooled_height, pooled_width, spatial_scale):
        # This just calls the original function during PyTorch execution
        return prroi_pool2d(features, rois, pooled_height, pooled_width, spatial_scale)

    @staticmethod
    def symbolic(g, features, rois, pooled_height, pooled_width, spatial_scale):
        return prroi_pooling_symbolic(g, features, rois, pooled_height, pooled_width, spatial_scale)

# --- Model Definition ---

class MyModel(nn.Module):
    """
    A simple model that uses the PreciseRoIPooling layer.
    """
    def __init__(self, pooled_height, pooled_width, spatial_scale):
        super().__init__()
        self.pooled_height = pooled_height
        self.pooled_width = pooled_width
        self.spatial_scale = spatial_scale
        # A dummy conv layer to create a feature map
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()

    def forward(self, features, rois):
        # In a real model, features would come from a backbone
        x = self.relu(self.conv1(features))
        
        # Use the ONNX wrapper for pooling
        pooled_features = PrRoIPoolingOnnxWrapper.apply(
            x, rois, self.pooled_height, self.pooled_width, self.spatial_scale
        )
        return pooled_features

def main():
    print("Exporting model to ONNX...")

    # Check if CUDA is available
    if not torch.cuda.is_available():
        print("CUDA is not available. This script requires a GPU.")
        return
    device = torch.device("cuda")

    # Model parameters
    pooled_height = 7
    pooled_width = 7
    spatial_scale = 1.0 / 16.0  # Example scale

    # Create an instance of the model and move it to the GPU
    model = MyModel(pooled_height, pooled_width, spatial_scale).to(device)
    model.eval()

    # Dummy inputs for tracing the model, created on the GPU
    batch_size = 1
    num_channels = 3
    feature_h = 224
    feature_w = 224
    num_rois = 10

    dummy_features = torch.randn(batch_size, num_channels, feature_h, feature_w, device=device)
    # RoIs format: (batch_index, x1, y1, x2, y2)
    dummy_rois = torch.randn(num_rois, 5, device=device)
    dummy_rois[:, 0] = 0 # all rois belong to the first image in the batch
    dummy_rois[:, 1:] *= 100 # scale rois

    # Export the model
    torch.onnx.export(
        model,
        (dummy_features, dummy_rois),
        "prroi_model.onnx",
        input_names=["features", "rois"],
        output_names=["pooled_features"],
        opset_version=18, # Use a reasonably modern opset
        verbose=True,
        dynamic_axes={
            'features': {0: 'batch_size', 2: 'height', 3: 'width'},
            'rois': {0: 'num_rois'}
        }
    )
    print("Model exported successfully to prroi_model.onnx")

if __name__ == '__main__':
    main()
