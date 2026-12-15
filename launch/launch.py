import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    """
    生成启动描述，用于启动 AirSim 追踪节点。
    """
    # 获取包的共享目录路径
    pkg_share_path = get_package_share_directory('airsim_tracker')

    # 构建模型文件的默认路径
    default_engine_path = os.path.join(pkg_share_path, 'models', 'balloon_modelopt_int8.engine')

    default_nanotrack_backbone_path = os.path.join(pkg_share_path, 'models', 'nanotrack_backbone_fp16.engine')
    default_nanotrack_head_path = os.path.join(pkg_share_path, 'models', 'nanotrack_head_fp16.engine')

    # --- 声明启动参数 ---
    declare_trt_engine_path_arg = DeclareLaunchArgument(
        'trt_engine_path',
        # 使用我们刚刚构建的路径作为默认值
        default_value=default_engine_path,
        description='Path to the TensorRT engine file.'
    )

    declare_nanotrack_backbone_arg = DeclareLaunchArgument(
        'nanotrack_backbone',
        default_value=default_nanotrack_backbone_path,
        description='Path to the NanoTrack backbone engine file.'
    )

    declare_nanotrack_head_arg = DeclareLaunchArgument(
        'nanotrack_head',
        default_value=default_nanotrack_head_path,
        description='Path to the NanoTrack head engine file.'
    )

    declare_target_class_id_arg = DeclareLaunchArgument(
        'target_class_id',
        default_value='0',
        description='The class ID of the target to track.'
    )

    declare_yolo_conf_threshold_arg = DeclareLaunchArgument(
        'yolo_conf_threshold',
        default_value='0.4',
        description='Confidence threshold for YOLO detection.'
    )

    declare_show_video_arg = DeclareLaunchArgument(
        'show_video',
        default_value='True',
        description='Set to "False" to disable publishing the debug /airsim/image_raw topic.'
    )

    declare_profile_arg = DeclareLaunchArgument(
        'profile',
        default_value='False',
        description='Per-stage timing harness: prints a one-line mean/p95/max summary every 60 frames.'
    )

    declare_gimbal_arg = DeclareLaunchArgument(
        'enable_gimbal',
        default_value='True',
        description='Deprecated compatibility argument; configure the gimbal in apm_bridge.'
    )

    # --- 追踪器相关参数 ---
    declare_tracker_type_arg = DeclareLaunchArgument(
        'tracker_type',
        default_value='nanotrack',
        description='Runtime tracker: NanoTrack fused with the grayscale DCF.'
    )

    declare_enable_dcf_arg = DeclareLaunchArgument(
        'enable_dcf',
        default_value='True',
        description='Fuse a grayscale DCF for a stable, low-jitter bounding-box center.'
    )

    declare_dcf_fixed_template_arg = DeclareLaunchArgument(
        'dcf_fixed_template',
        default_value='True',
        description='DCF learns the template only at init/re-anchor (no per-frame update) for maximum center stability.'
    )

    declare_dcf_lambda_arg = DeclareLaunchArgument(
        'dcf_lambda',
        default_value='0.0001',
        description='DCF filter regularization lambda (prevents noise overfitting, stabilizes the peak).'
    )

    declare_capture_rate_arg = DeclareLaunchArgument(
        'capture_rate',
        default_value='30.0',
        description='Image request pacing in Hz (engine produces on demand; keep in sync with AirSim settings CaptureFrameRate). <=0 disables.'
    )
    declare_publish_prediction_arg = DeclareLaunchArgument(
        'publish_prediction',
        default_value='False',
        description='Extrapolate bbox/LOS to the newest gimbal pose; False publishes at image capture time.'
    )

    # --- 定义要启动的节点 ---
    tracker_node = Node(
        package='airsim_tracker',
        executable='airsim_tracker_node',
        name='airsim_tracker',
        output='screen',
        emulate_tty=True, # 确保日志输出颜色正常
        parameters=[{
            'trt_engine_path': LaunchConfiguration('trt_engine_path'),
            'target_class_id': LaunchConfiguration('target_class_id'),
            'yolo_conf_threshold': LaunchConfiguration('yolo_conf_threshold'),
            'show_video': LaunchConfiguration('show_video'),
            'profile': LaunchConfiguration('profile'),
            'enable_gimbal': LaunchConfiguration('enable_gimbal'),
            'tracker_type': LaunchConfiguration('tracker_type'),
            'nanotrack_backbone': LaunchConfiguration('nanotrack_backbone'),
            'nanotrack_head': LaunchConfiguration('nanotrack_head'),
            'enable_dcf': LaunchConfiguration('enable_dcf'),
            'dcf_fixed_template': LaunchConfiguration('dcf_fixed_template'),
            'dcf_lambda': LaunchConfiguration('dcf_lambda'),
            'capture_rate': LaunchConfiguration('capture_rate'),
            'publish_prediction': LaunchConfiguration('publish_prediction'),
            'yolo_nms_threshold': 0.4,
            'yolo_interval': 4,  # YOLO 与 UE 渲染同 GPU: 2 时的级联突发(ROI→全图→4切块)会造成 editor 帧率凹陷
            'iou_reset_threshold': 0.4,
            'iou_calibrate_threshold': 0.8,
            'lost_max_count': 5,
            # Camera intrinsics of the simulator camera the mission script launches; sync with
            # apm_bridge/parameters/sitl_parameters.yaml as the mission writes it + AirSim
            # settings.json (drone_interceptor's yaml and apm_bridge's custom_link_parameters.yaml
            # carry the real camera instead). No launch argument: non-default
            # --hfov/--img-w/--img-h of the mission leave the tracker at these values.
            'camera.fov_deg': 72.0,
            'camera.width_px': 1536,
            'camera.height_px': 960,
        }]
    )

    # --- 返回完整的启动描述 ---
    return LaunchDescription([
        declare_trt_engine_path_arg,
        declare_nanotrack_backbone_arg,
        declare_nanotrack_head_arg,
        declare_target_class_id_arg,
        declare_yolo_conf_threshold_arg,
        declare_show_video_arg,
        declare_profile_arg,
        declare_gimbal_arg,
        declare_tracker_type_arg,
        declare_enable_dcf_arg,
        declare_dcf_fixed_template_arg,
        declare_dcf_lambda_arg,
        declare_capture_rate_arg,
        declare_publish_prediction_arg,
        tracker_node
    ])
