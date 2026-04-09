import argparse
import cv2
import numpy as np
import torch
import sys
import os
from scipy import signal
from collections import deque
from config import get_config

# ==========================================
#      用户配置区域（实时版）
# ==========================================
class DemoConfig:
    YAML_PATH = "configs/train_configs/PURE_PURE_UBFC-rPPG_PHYSMAMBA_BASIC.yaml"
    MODEL_WEIGHTS_PATH = "logs/.../PreTrainedModels/PURE_PURE_UBFC_PhysMamba_Epoch19.pth" # 请确保路径正确
    
    # --- 实时版关键修改 ---
    CAMERA_INDEX = 0      # 摄像头编号，通常内置摄像头为 0
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    FS = 30               # 摄像头目标采样率（帧率）
    CHUNK_LENGTH = 128    
    INPUT_SIZE = 128     
    PREPROCESS_TYPE = 'DiffNormalized' 

# [此处保留你原来的 PhysMamba 导入逻辑和 VideoDemo 类的前半部分]

class VideoDemo:
    def __init__(self):
        # ... [保留原来的初始化代码，包括 Hotfix 和权重加载] ...
        self.config = self._load_and_override_config()
        self.device = torch.device(DemoConfig.DEVICE)
        # (假设模型已在此处加载完毕)

    # ... [保留 preprocess_frame, calculate_hr, draw_graph 方法] ...

    def run_realtime(self):
        """
        实时监测主函数
        """
        # 1. 初始化摄像头
        cap = cv2.VideoCapture(DemoConfig.CAMERA_INDEX)
        
        # 尝试设置摄像头参数以达到最佳性能
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        if not cap.isOpened():
            print(f"[Error] 无法打开摄像头: {DemoConfig.CAMERA_INDEX}")
            return

        print("\n=== 实时监测已启动 ===")
        print("操作指南:")
        print(" - 保持面部正对摄像头")
        print(" - 按 'q' 键退出程序")
        print(" - 按 's' 键保存当前画面截图")

        input_buffer = []
        prev_face = None
        current_hr = 0.0
        frame_count = 0
        
        # 为了波形显示平滑，预填缓冲区
        self.wave_buffer = deque([0]*200, maxlen=200)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 镜像翻转（符合自拍习惯）
                frame = cv2.flip(frame, 1)
                
                # 预处理
                processed, face_raw, face_box = self.preprocess_frame(frame, prev_face)
                prev_face = face_raw
                
                if processed is not None:
                    input_buffer.append(processed)
                    if len(input_buffer) > self.chunk_len:
                        input_buffer.pop(0)
                    
                    # 满足长度后，每隔 5 帧进行一次推理（减少计算开销，提高实时性）
                    if len(input_buffer) == self.chunk_len and frame_count % 5 == 0:
                        tensor = torch.tensor(np.array(input_buffer), dtype=torch.float32)
                        tensor = tensor.permute(1, 0, 2, 3).unsqueeze(0).to(self.device)
                        
                        with torch.no_grad():
                            out = self.model(tensor)
                            rppg = out[0] if isinstance(out, tuple) else out
                            rppg_np = rppg.cpu().numpy().flatten()
                            
                            # 计算心率并平滑处理
                            new_hr = self.calculate_hr(rppg_np)
                            if 45 < new_hr < 180: # 合法心率过滤
                                current_hr = current_hr * 0.7 + new_hr * 0.3 if current_hr else new_hr
                            
                            # 将最新的信号点加入波形图
                            self.wave_buffer.append(rppg_np[-1])

                # 绘制UI
                if face_box is not None:
                    (fx, fy, fw, fh) = face_box
                    cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (0, 255, 0), 2)
                    hr_text = f"HR: {int(current_hr)}" if current_hr > 0 else "Calculating..."
                    cv2.putText(frame, hr_text, (fx, fy - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                self.draw_graph(frame, self.wave_buffer)
                
                # 显示画面
                cv2.imshow('PhysMamba Real-time rPPG', frame)
                
                # 按键处理
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    cv2.imwrite('snapshot.jpg', frame)
                    print("\n[Info] 截图已保存至 snapshot.jpg")

                frame_count += 1

        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("\n程序已关闭。")

if __name__ == "__main__":
    demo = VideoDemo()
    demo.run_realtime()