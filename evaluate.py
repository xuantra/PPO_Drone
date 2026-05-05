import numpy as np
import pandas as pd
import torch as th
from drone_env import AdaptiveDroneEnv
from stable_baselines3 import PPO
import matplotlib.pyplot as plt

# --- 1. Định nghĩa bộ điều khiển PID (Mục 2.2.4 & 4.2) ---
class PIDController:
    def __init__(self, kp, ki, kd, dt):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt # Theo mục 2.2.1 là 0.02s
        
        self.integral = 0
        self.prev_error = 0
        # Giới hạn tích phân để tránh hiện tượng vọt lố (Anti-windup)
        self.integral_limit = 0.5 

    def compute(self, target, current):
        error = target - current
        
        # 1. Thành phần Proportional (P)
        p_out = self.kp * error
        
        # 2. Thành phần Integral (I) có giới hạn
        self.integral += error * self.dt
        self.integral = np.clip(self.integral, -self.integral_limit, self.integral_limit)
        i_out = self.ki * self.integral
        
        # 3. Thành phần Derivative (D)
        derivative = (error - self.prev_error) / self.dt
        self.prev_error = error
        d_out = self.kd * derivative
        
        # 4. Lực đẩy bù trọng lực (Hover Thrust) - Cực kỳ quan trọng
        # Trọng lực m*g = 1.0 * 9.81 = 9.81N. 
        # Lực đẩy tối đa 4 động cơ = 5.0 * 4 = 20.0N.
        # Mức ga lơ lửng lý thuyết = 9.81 / 20.0 = 0.4905
        hover_thrust = 0.49
        # Tổng hợp tín hiệu điều khiển
        u = hover_thrust + p_out + i_out + d_out
        
        # Giới hạn đầu ra trong khoảng action space [0, 1]
        return np.clip(u, 0, 1)


# Hàm đánh giá hiệu suất
def run_robustness_test():
    env = AdaptiveDroneEnv()
    target_z = 2.0
    duration = 20.0  # Tăng thời gian lên 20s để xem quá trình hồi phục
    steps = int(duration / env.dt)
    
    # Load model PPO
    env_ppo = AdaptiveDroneEnv() # Tạo env riêng
    model = PPO.load("ppo_uav_adaptive_model", env=env_ppo)
    obs_p, _ = env_ppo.reset(seed=42)
    ppo_z = []
    for t in range(steps):
        if t == 500: env_ppo.unwrapped.m *= 1.20
        action, _ = model.predict(obs_p, deterministic=True)
        obs_p, _, _, _, _ = env_ppo.step(action)
        ppo_z.append(env_ppo.state[0])

    # --- CHẠY RIÊNG CHO PID (Reset hoàn toàn) ---
    env_pid = AdaptiveDroneEnv() # Tạo env mới tinh
    pid = PIDController(kp=1.5, ki=0.5, kd=0.8, dt=env_pid.dt)
    obs_i, _ = env_pid.reset(seed=42)
    pid_z = []
    for t in range(steps):
        if t == 500: env_pid.unwrapped.m *= 1.20
        u = pid.compute(target_z, env_pid.state[0])
        # Đảm bảo action là mảng 4 phần tử và chuẩn hóa
        action_pid = np.array([u, u, u, u], dtype=np.float32) 
        obs_i, _, _, _, _ = env_pid.step(action_pid)
        pid_z.append(env_pid.state[0])

    # --- VẼ BIỂU ĐỒ SO SÁNH (FIGURE 5) ---
    time_axis = np.linspace(0, duration, steps)
    plt.figure(figsize=(12, 6))
    plt.plot(time_axis, pid_z, label='Traditional PID', color='red', linestyle='--')
    plt.plot(time_axis, ppo_z, label='Proposed PPO (Adaptive)', color='blue', linewidth=2)
    
    plt.axvline(x=10, color='black', linestyle=':', label='20% Mass Increase')
    plt.axhline(y=target_z, color='gray', linestyle='-')
    
    plt.xlabel('Time (s)')
    plt.ylabel('Altitude (m)')
    plt.title('Robustness under Sudden Mass Variation')
    plt.legend()
    plt.grid(True)
    plt.savefig("figure_5_robustness.png", dpi=300)
    plt.show()

#hàm so sánh hiệu suất giữa PPO và PID 
def evaluate_metrics():
    env = AdaptiveDroneEnv()
    target_z = 2.0
    duration = 20.0
    steps = int(duration / env.dt)
    
    # 1. Load PPO Model
    model = PPO.load("ppo_uav_adaptive_model")
    
    # 2. Setup PID
    pid = PIDController(kp=0.8, ki=0.2, kd=0.5, dt=env.dt)
    
    # Khởi tạo lưu trữ
    results = {'PPO': [], 'PID': []}
    
    for mode in ['PPO', 'PID']:
        obs, _ = env.reset(seed=42)
        # Ép độ cao ban đầu về 3.0m để khớp với Figure 5
        env.unwrapped.state[0] = 3.0 
        
        z_history = []
        for t in range(steps):
            # Giả lập tăng tải trọng 20% tại t=10s
            if t == int(10 / env.dt):
                env.unwrapped.m *= 1.20
            
            if mode == 'PPO':
                action, _ = model.predict(obs, deterministic=True)
            else:
                u = pid.compute(target_z, env.state[0])
                action = np.array([u, u, u, u])
                
            obs, _, _, _, _ = env.step(action)
            z_history.append(env.state[0])
        
        results[mode] = np.array(z_history)

    # 3. Tính toán MAE và RMSE
    metrics = []
    for mode in ['PPO', 'PID']:
        errors = results[mode] - target_z
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors**2))
        max_error = np.max(np.abs(errors))
        metrics.append([mode, mae, rmse, max_error])

    # In bảng kết quả
    df = pd.DataFrame(metrics, columns=['Controller', 'MAE (m)', 'RMSE (m)', 'Max Error (m)'])
    print("\nTable 2: Quantitative Performance Comparison")
    print(df.to_string(index=False))
    
    # Xuất ra CSV để bạn copy vào bài báo
    df.to_csv("performance_metrics.csv", index=False)



if __name__ == "__main__":
    #run_comparison()
    #run_robustness_test()
    evaluate_metrics()