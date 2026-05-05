import os
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from drone_env import AdaptiveDroneEnv

# --- 1. Khởi tạo môi trường và thư mục ---
log_dir = "./drone_results/"
os.makedirs(log_dir, exist_ok=True)

env = AdaptiveDroneEnv() 
env = Monitor(env, log_dir) 

# --- 2. Cấu hình mô hình PPO ---
# Tăng learning_rate lên 5e-4 để hội tụ nhanh hơn trên CPU cũ
policy_kwargs = dict(
    activation_fn=th.nn.Tanh,
    net_arch=dict(pi=[64, 64], vf=[64, 64])
)

model = PPO(
    "MlpPolicy", 
    env, 
    learning_rate=5e-4, 
    verbose=1, 
    policy_kwargs=policy_kwargs,
    tensorboard_log=log_dir
)

# --- 3. Cấu hình Callback (Lưu model mỗi 50k bước) ---
checkpoint_callback = CheckpointCallback(
    save_freq=50000, 
    save_path=os.path.join(log_dir, 'checkpoints/'),
    name_prefix='ppo_drone_model'
)

# --- 4. Huấn luyện ---
total_steps = 2000000 # Bạn có thể nâng lên 500000 nếu có thời gian
print(f"Bắt đầu huấn luyện {total_steps} bước...")

model.learn(
    total_timesteps=total_steps, 
    callback=checkpoint_callback,
    progress_bar=True # Hiển thị thanh tiến trình
)

# Lưu model cuối cùng
model.save("ppo_uav_adaptive_model")
print("Huấn luyện hoàn tất!")

# --- 5. Hàm vẽ biểu đồ hội tụ chuẩn (Sử dụng cho báo cáo) ---
def plot_training_results(log_folder, steps):
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from stable_baselines3.common.results_plotter import load_results, ts2xy

    try:
        results = load_results(log_folder)
        x, y = ts2xy(results, 'timesteps')
    except:
        print("Không tìm thấy file log.")
        return

    # Làm mượt dữ liệu
    window = 20
    y_smoothed = np.convolve(y, np.ones(window)/window, mode='valid')
    x_smoothed = x[len(x) - len(y_smoothed):]

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    plt.plot(x_smoothed, y_smoothed, color='#1f77b4', label='Learning Curve')
    
    # Tự động điều chỉnh trục X theo số bước đã train
    plt.xlim(0, steps)
    plt.xlabel('Timesteps', fontweight='bold')
    plt.ylabel('Cumulative Reward', fontweight='bold')
    plt.title('Training Convergence', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(log_folder, "convergence_report.png"), dpi=300)
    plt.show()

# Gọi hàm vẽ sau khi hoàn tất
plot_training_results(log_dir, total_steps)