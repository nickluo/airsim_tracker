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
        description='Set to "False" to disable the OpenCV display window.'
    )

    declare_gimbal_arg = DeclareLaunchArgument(
        'enable_gimbal',
        default_value='False',
        description='Set to "True" to use gimbal, "False" to use strapdown mode.'
    )
    
    # --- 新增追踪器相关参数 ---
    declare_tracker_type_arg = DeclareLaunchArgument(
        'tracker_type',
        default_value='nanotrack',
        description='Type of tracker to use: csrt, pytracking, or nanotrack'
    )
    
    declare_pytracking_name_arg = DeclareLaunchArgument(
        'pytracking_name',
        default_value='dimp',
        description='PyTracking tracker name (e.g., dimp)'
    )
    
    declare_pytracking_param_arg = DeclareLaunchArgument(
        'pytracking_param',
        default_value='dimp18',
        description='PyTracking parameter file (e.g., dimp18, prdimp18)'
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
            'enable_gimbal': LaunchConfiguration('enable_gimbal'),
            'tracker_type': LaunchConfiguration('tracker_type'),
            'nanotrack_backbone': LaunchConfiguration('nanotrack_backbone'),
            'nanotrack_head': LaunchConfiguration('nanotrack_head'),
            'pytracking_name': LaunchConfiguration('pytracking_name'),
            'pytracking_param': LaunchConfiguration('pytracking_param'),
            'yolo_nms_threshold': 0.4,
            'yolo_interval': 2,
            'iou_reset_threshold': 0.4,
            'iou_calibrate_threshold': 0.8,
            'lost_max_count': 5,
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
        declare_gimbal_arg,
        declare_tracker_type_arg,
        declare_pytracking_name_arg,
        declare_pytracking_param_arg,
        tracker_node
    ])

