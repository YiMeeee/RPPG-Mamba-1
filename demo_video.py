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
#      用户配置区域
# ==========================================
class DemoConfig:
    # 1. 配置文件路径
    YAML_PATH = "configs/train_configs/PURE_PURE_UBFC-rPPG_PHYSMAMBA_BASIC.yaml"
    
    # 2. 模型权重路径
    MODEL_WEIGHTS_PATH = "logs/UBFC-rPPG_SizeW128_SizeH128_ClipLength128_DataTypeDiffNormalized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse/PreTrainedModels/PURE_PURE_UBFC_PhysMamba_Epoch19.pth" 
    
    # 3. 输入视频路径 (请确保文件名正确)
    VIDEO_PATH = "test.mp4"
    
    # 4. 其他参数
    DEVICE = "cuda:0"
    FS = 30              
    CHUNK_LENGTH = 128   
    INPUT_SIZE = 128     
    PREPROCESS_TYPE = 'DiffNormalized' 

# 尝试导入模型
try:
    from neural_methods.model.PhysMamba import PhysMamba
except ImportError:
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from neural_methods.model.PhysMamba import PhysMamba

class VideoDemo:
    def __init__(self):
        self.config = self._load_and_override_config()
        self.device = torch.device(DemoConfig.DEVICE)
        
        print(f"\n[Info] Initializing on {DemoConfig.DEVICE}...")
        self.model = PhysMamba(self.config).to(self.device)
        
        # =======================================================
        # 【关键修复】自动修正 PhysMamba 中的 CfgNode 参数类型错误
        # =======================================================
        print("[Info] Applying hotfix for PhysMamba parameters...")
        fixed_count = 0
        for name, module in self.model.named_modules():
            # 检查是否有 'theta' 属性，且不是数字类型
            if hasattr(module, 'theta'):
                val = module.theta
                if not isinstance(val, (float, int)):
                    # 尝试将其转换为 float
                    try:
                        # 尝试从 Node 中提取值，或者直接转换
                        if hasattr(val, 'THETA'): # 如果是包含 THETA 的节点
                            new_val = float(val.THETA)
                        else:
                            new_val = float(val) # 尝试直接转换
                        
                        module.theta = new_val
                        fixed_count += 1
                    except Exception as e:
                        # 转换失败，强制设为默认值 0.0 (通常这是一个阈值参数)
                        module.theta = 0.0
                        print(f"[Warning] Failed to convert theta in {name}, forcing to 0.0")
        
        if fixed_count > 0:
            print(f"[Success] Fixed {fixed_count} parameter(s) in model.")
        # =======================================================

        if os.path.exists(DemoConfig.MODEL_WEIGHTS_PATH):
            print(f"[Info] Loading weights: {DemoConfig.MODEL_WEIGHTS_PATH}")
            state_dict = torch.load(DemoConfig.MODEL_WEIGHTS_PATH, map_location=self.device)
            new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            self.model.load_state_dict(new_state_dict)
        else:
            print(f"[Error] Weights not found: {DemoConfig.MODEL_WEIGHTS_PATH}")
            exit()
        
        self.model.eval()
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.chunk_len = DemoConfig.CHUNK_LENGTH
        self.fs = DemoConfig.FS
        self.wave_buffer = deque(maxlen=200) 

    def _load_and_override_config(self):
        parser = argparse.ArgumentParser()
        parser.add_argument('--config_file', default=DemoConfig.YAML_PATH, type=str)
        parser.add_argument('opts', default=None, nargs=argparse.REMAINDER)
        args = parser.parse_args()
        config = get_config(args)
        config.defrost()
        config.DEVICE = DemoConfig.DEVICE
        config.TEST.DATA.PREPROCESS.CHUNK_LENGTH = DemoConfig.CHUNK_LENGTH
        config.TEST.DATA.PREPROCESS.DATA_TYPE = [DemoConfig.PREPROCESS_TYPE]
        config.TEST.DATA.PREPROCESS.RESIZE.H = DemoConfig.INPUT_SIZE
        config.TEST.DATA.PREPROCESS.RESIZE.W = DemoConfig.INPUT_SIZE
        config.freeze()
        return config

    def preprocess_frame(self, frame, prev_frame=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) == 0: return None, None, None

        (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
        face_coords = (x, y, w, h)

        cx, cy = x + w//2, y + h//2
        size = int(max(w, h) * 1.2)
        x1, y1 = max(0, cx - size//2), max(0, cy - size//2)
        x2, y2 = min(frame.shape[1], cx + size//2), min(frame.shape[0], cy + size//2)
        
        face_roi = frame[y1:y2, x1:x2]
        if face_roi.size == 0: return None, None, None
        
        resized = cv2.resize(face_roi, (DemoConfig.INPUT_SIZE, DemoConfig.INPUT_SIZE))
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        processed = None
        if DemoConfig.PREPROCESS_TYPE == 'DiffNormalized':
            if prev_frame is not None:
                diff = resized.astype(np.float32) - prev_frame.astype(np.float32)
                processed = (diff - np.mean(diff)) / (np.std(diff) + 1e-7)
                processed = processed.transpose(2, 0, 1)
        else:
            processed = resized.astype(np.float32) / 255.0
            processed = (processed - 0.5) / 0.5
            processed = processed.transpose(2, 0, 1)

        return processed, resized, face_coords

    def calculate_hr(self, signal_data):
        signal_data = signal_data.flatten()
        nyq = 0.5 * self.fs
        b, a = signal.butter(2, [0.7/nyq, 4.0/nyq], btype='bandpass')
        filtered = signal.filtfilt(b, a, signal_data)
        
        n = len(filtered)
        freqs = np.fft.rfftfreq(n, 1/self.fs)
        mag = np.abs(np.fft.rfft(filtered))
        
        valid = (freqs >= 0.7) & (freqs <= 4.0)
        if not np.any(valid): return 0.0
        
        peak_freq = freqs[valid][np.argmax(mag[valid])]
        return peak_freq * 60.0

    def draw_graph(self, frame, data_buffer):
        if len(data_buffer) < 2: return
        h, w, _ = frame.shape
        graph_w = 300
        graph_h = 150
        start_x = w - graph_w - 20
        start_y = h // 2 

        data = list(data_buffer)
        min_val, max_val = min(data), max(data)
        if max_val - min_val == 0: return

        points = []
        for i, val in enumerate(data):
            x = start_x + int((i / len(data_buffer)) * graph_w)
            norm_val = (val - min_val) / (max_val - min_val)
            y = start_y + graph_h - int(norm_val * graph_h)
            points.append((x, y))

        for i in range(1, len(points)):
            cv2.line(frame, points[i-1], points[i], (0, 0, 255), 2)

    def run(self):
        if not os.path.exists(DemoConfig.VIDEO_PATH):
            print(f"[Error] Video file not found: {DemoConfig.VIDEO_PATH}")
            return

        cap = cv2.VideoCapture(DemoConfig.VIDEO_PATH)
        
        # 1. 获取准确尺寸
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        max_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if width == 0:
            print("[Error] Could not read video.")
            return

        # 2. 使用 XVID 编码 (Headless 兼容性好)
        save_path = 'output_demo.avi'
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out_writer = cv2.VideoWriter(save_path, fourcc, 30.0, (width, height))
        
        print(f"\n=== Processing Video: {DemoConfig.VIDEO_PATH} ===")
        print(f"Size: {width}x{height}, Frames: {max_frames}")
        print(f"Result will be saved to '{save_path}'")
        
        input_buffer = []
        prev_face = None
        current_hr = 0.0
        frame_idx = 0
        self.wave_buffer.extend([0]*50)

        while True:
            ret, frame = cap.read()
            if not ret:
                print(f"\n[Info] Finished. Saved to {save_path}")
                break
            
            processed, face_raw, face_box = self.preprocess_frame(frame, prev_face)
            prev_face = face_raw
            
            if processed is not None:
                input_buffer.append(processed)
                if len(input_buffer) > self.chunk_len: input_buffer.pop(0)
                
                if len(input_buffer) == self.chunk_len and frame_idx % 10 == 0:
                    tensor = torch.tensor(np.array(input_buffer), dtype=torch.float32)
                    tensor = tensor.permute(1, 0, 2, 3).unsqueeze(0).to(self.device)
                    
                    with torch.no_grad():
                        out = self.model(tensor)
                        rppg = out[0] if isinstance(out, tuple) else out
                        rppg_np = rppg.cpu().numpy().flatten()
                        
                        new_hr = self.calculate_hr(rppg_np)
                        current_hr = current_hr * 0.8 + new_hr * 0.2 if current_hr else new_hr
                        
                        for val in rppg_np[-10:]: 
                            self.wave_buffer.append(val)
                        
                        sys.stdout.write(f"\rProcessing Frame: {frame_idx}/{max_frames} | HR: {current_hr:.1f} BPM")
                        sys.stdout.flush()

            if face_box is not None:
                (fx, fy, fw, fh) = face_box
                cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (0, 255, 0), 2)
                hr_text = f"{int(current_hr)}" if current_hr > 0 else "--"
                cv2.putText(frame, hr_text, (fx, fy - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            self.draw_graph(frame, self.wave_buffer)
            out_writer.write(frame)
            frame_idx += 1

        cap.release()
        out_writer.release()
        print("\nDone!")

if __name__ == "__main__":
    VideoDemo().run()