import gymnasium as gym
from gymnasium import spaces
import numpy as np

class AdaptiveDroneEnv(gym.Env):
    def __init__(self):
        super(AdaptiveDroneEnv, self).__init__()
        # Thiết lập không gian hành động và quan sát
        self.action_space = spaces.Box(low=0, high=1, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1, high=1, shape=(10,), dtype=np.float32)
        # Tham số vật lý mặc định (sẽ được domain randomization thay đổi)
        self.m_nominal = 1.0        
        self.g = 9.81            
        # delta time cho mô phỏng   
        self.dt = 0.02              
        self.target_z = 2.0         
        self.state = None
        self.steps_count = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)        
        # 1. Domain Randomization - Thay đổi ngẫu nhiên các tham số vật lý mỗi khi reset
        #thay đổi ngẫu nhiên khối lượng để Agent phải học cách điều chỉnh lực đẩy cho các trọng lượng khác nhau
        self.m = np.random.uniform(0.85, 1.15)   
        # Thay đổi ngẫu nhiên chiều dài cánh tay để tạo ra sự không đồng đều giữa các động cơ         
        self.L = np.random.uniform(0.20, 0.30)     
        # Thêm ngẫu nhiên sự không đồng đều giữa các động cơ để tăng tính thực tế  
        # moment quán tính trên trục x và y     
        self.Ixx = self.Iyy = np.random.uniform(0.008, 0.012) 
        # hệ số lực đẩy của motor (thay đổi để Agent phải học cách điều chỉnh lực đẩy cho các động cơ khác nhau)
        self.thrust_coeff = np.random.uniform(0.90, 1.10) 
        
        # Ép Agent phải học cả cách bay lên và hạ xuống để đạt 2m
        self.state = np.zeros(10, dtype=np.float32)
        self.state[0] = 3.5 #np.random.uniform(0.5, 3.5)  # z khởi tạo ngẫu nhiên trong khoảng 0.5m đến 3.5m
        self.steps_count = 0        
        return self._get_obs(), {}

# Hàm quan sát được thiết kế để cung cấp thông tin về sai số độ cao và các trạng thái liên quan, giúp Agent học cách điều chỉnh lực đẩy một cách hiệu quả
    def _get_obs(self):
        z, vx, vy, vz, phi, theta, psi, p, q, r = self.state
        z_error = np.clip((z - self.target_z) / 2.0, -1, 1)
        v_norms = np.clip(self.state[1:4] / 10.0, -1, 1)
        obs = np.concatenate([[z_error], v_norms, self.state[4:]])
        return obs.astype(np.float32)
# Hàm step được thiết kế để mô phỏng động lực học của drone một cách đơn giản nhưng vẫn phản ánh được các yếu tố quan trọng như lực đẩy, trọng lực và các yếu tố ngẫu nhiên từ domain randomization. Hàm thưởng được cải thiện để khuyến khích Agent duy trì độ cao mục tiêu và tránh bay quá xa, đồng thời phạt tốc độ quá lớn để đảm bảo an toàn cho drone.
    def step(self, action):
        self.steps_count += 1
        z, vx, vy, vz, phi, theta, psi, p, q, r = self.state
        
        # Lực đẩy cân bằng lý thuyết (Hover)
        f_hover = (self.m * self.g) / 4.0
        
        # Mở rộng dải lực đẩy để Agent có biên độ điều chỉnh mạnh hơn
        # f_motors sẽ nằm trong khoảng [0.5 * f_hover, 1.5 * f_hover]
        f_motors = f_hover + (action - 0.5) * f_hover
        f_motors = np.clip(f_motors, 0, f_hover * 2.5) 

        total_thrust = np.sum(f_motors)
        az = (total_thrust * np.cos(phi) * np.cos(theta) - self.m * self.g) / self.m
        
        new_vz = vz + az * self.dt
        new_z = z + new_vz * self.dt
        
        self.state[0] = new_z
        self.state[3] = new_vz
        
        # --- CẢI THIỆN HÀM THƯỞNG: GAUSSIAN REWARD ---
        z_error_val = np.abs(new_z - self.target_z)
        
        # Thưởng cao nhất khi sai số gần bằng 0, giảm dần khi ra xa
        # Giúp tránh hiện tượng Gradient bị triệt tiêu khi bay quá xa
        dist_reward = np.exp(-2.0 * z_error_val) 
        
        # Phạt tốc độ quá lớn để Drone không bay vọt lên vũ trụ
        velocity_penalty = -0.1 * np.abs(new_vz)
        
        reward = 10.0 * dist_reward + velocity_penalty - 0.01 * np.sum(action**2)
        
        # Điều kiện kết thúc đối xứng (Biên trên và biên dưới)
        terminated = False
        if new_z < 0.3 or new_z > 4.5 or self.steps_count > 1000:
            terminated = True
            # Phạt nặng khi vi phạm biên để Agent không "chọn" cách bay ra ngoài
            reward -= 50.0 
                
        return self._get_obs(), reward, terminated, False, {}