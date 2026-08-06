#!/usr/bin/python
import cosysairsim as airsim
import time
# import cv2
import numpy as np
import threading

# 连接到AirSim模拟器
client = airsim.MultirotorClient()
client.confirmConnection()

# 指定要控制的无人机名称（与settings.json中一致）
interceptor_name = "Copter"
vehicle_name = "TargetDrone"

movement_test = True  # 是否进行运动测试
movement_radius = 40.0  # 圆周半径（米）
movement_speed = 10.0  # 目标无人机的移动速度（米/秒）

print(f"控制无人机: {vehicle_name}")

# 解锁并起飞
print("正在解锁并准备起飞...")
client.enableApiControl(True, vehicle_name)
client.armDisarm(True, vehicle_name)

# 记录起飞点位置
takeoff_state = client.getMultirotorState(vehicle_name=vehicle_name)
takeoff_position = takeoff_state.kinematics_estimated.position
print(f"起飞点位置: ({takeoff_position.x_val}, {takeoff_position.y_val}, {takeoff_position.z_val})")

new_scale = airsim.Vector3r(1.5, 1.5, 1.5)
client.simSetObjectScale(vehicle_name, new_scale)

client.takeoffAsync(vehicle_name=vehicle_name).join()

try:
    pose_original = client.simGetObjectPose(interceptor_name)

    # Convert to numpy arrays for easier calculation
    pos1_np = np.array([pose_original.position.x_val, pose_original.position.y_val, pose_original.position.z_val])
    
    

except Exception as e:
    print(f"An error occurred: {e}")


# 获取当前位置并稍微升高
state = client.getMultirotorState(vehicle_name=vehicle_name)
z = state.kinematics_estimated.position.z_val
print(f"当前高度: {z}")

# 移动到当前位置上方5米处并悬停
# moveToPositionAsync(x, y, z, velocity)
# z轴在NED坐标系中是向下的，所以要飞得更高，需要使用一个更小的负值。
hover_alt = z - 70
print(f"准备移动到高度 {hover_alt} 并悬停...")
client.moveToPositionAsync(state.kinematics_estimated.position.x_val, 
                           state.kinematics_estimated.position.y_val, 
                           hover_alt, 
                           velocity=10.0, 
                           vehicle_name=vehicle_name).join()

print("无人机已到达指定位置并悬停。")

pose2 = client.simGetObjectPose(vehicle_name)
pos2_np = np.array([pose2.position.x_val, pose2.position.y_val, pose2.position.z_val])
# # Calculate the relative position of vehicle2 with respect to vehicle1
relative_position = pos2_np - pos1_np
print(f"Position of {vehicle_name}: {pos2_np}")
print(f"Relative position of {vehicle_name} with respect to {interceptor_name}: {relative_position}\n")

# 开始圆周运动
if movement_test:
    input('按Enter键开始圆周运动...')
    print(f"开始以{movement_speed}m/s速度做圆周运动, 按Enter键结束...")
else:
    print("按Enter键结束...")

radius = movement_radius  # 圆周半径（米）
velocity = movement_speed  # 线速度（m/s）
angular_velocity = velocity / radius  # 角速度（rad/s）
dt = 0.1  # 时间步长（秒）

# 圆心位置（当前位置）
state = client.getMultirotorState(vehicle_name=vehicle_name)
center_x = state.kinematics_estimated.position.x_val
center_y = state.kinematics_estimated.position.y_val
center_z = state.kinematics_estimated.position.z_val

# 用于检测用户输入的标志
stop_flag = [False]

def wait_for_input():
    input()
    stop_flag[0] = True

# 启动输入监听线程
input_thread = threading.Thread(target=wait_for_input)
input_thread.daemon = True
input_thread.start()

# 圆周运动
angle = 0
while not stop_flag[0]:
    if (movement_test):
        # 计算速度分量
        vx = velocity * np.sin(angle)
        vy = -velocity * np.cos(angle)
        # vz = 0

        state = client.getMultirotorState(vehicle_name=vehicle_name)
        vz = (state.kinematics_estimated.position.z_val + 70) / dt  # 保持高度不变
        
        # 设置速度
        client.moveByVelocityAsync(vx, vy, vz, duration=dt, vehicle_name=vehicle_name).join()
        
        # 更新角度
        angle += angular_velocity * dt
        if angle > 2 * np.pi:
            angle -= 2 * np.pi
    
    time.sleep(dt)

# 停止运动
client.moveByVelocityAsync(0, 0, 0, duration=1, vehicle_name=vehicle_name).join()
# print("停止圆周运动")

# 返回起飞点
print("正在返回起飞点...")
client.moveToPositionAsync(takeoff_position.x_val, 
                           takeoff_position.y_val, 
                           takeoff_position.z_val, 
                           velocity=10.0, 
                           vehicle_name=vehicle_name).join()
print("已返回起飞点")

# 降落
print("正在降落...")
client.landAsync(vehicle_name=vehicle_name).join()

# 上锁
client.armDisarm(False, vehicle_name)

# 释放控制
client.enableApiControl(False, vehicle_name)

print("程序结束。")
