# 修改后的代码

import sys
import os
# 先行加载 torch 并设置 DLL 路径，避免后续导入失败
try:
    _torch_lib = os.path.join(sys.prefix, 'Lib', 'site-packages', 'torch', 'lib')
    if os.path.isdir(_torch_lib):
        os.add_dll_directory(_torch_lib)
    import torch
    print(f"[UI] Torch early-load: {torch.__version__}, cuda={torch.cuda.is_available()}")
except Exception as _e:
    print(f"[UI] Torch early-load failed: {_e}")

import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton, QLabel, QVBoxLayout, QHBoxLayout,
                             QWidget, QFileDialog, QComboBox, QSlider, QStyle, QStyleFactory,
                             QFrame, QSplitter, QGroupBox, QGridLayout, QMessageBox, QProgressBar,
                             QCheckBox, QPlainTextEdit, QScrollArea, QSizePolicy)
from PyQt5.QtGui import QPixmap, QImage, QFont, QPalette, QColor, QIcon
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread, QSize
import qdarkstyle
import time
# 在导入深度学习库前禁用 GPU 检测，避免启动卡顿
os.environ.pop('CUDA_VISIBLE_DEVICES', None)
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('OMP_NUM_THREADS', '1')
# 预先添加 torch DLL 搜索目录，避免 Windows 下 c10.dll 依赖解析失败
try:
    _torch_lib = os.path.join(sys.prefix, 'Lib', 'site-packages', 'torch', 'lib')
    if os.path.isdir(_torch_lib):
        os.add_dll_directory(_torch_lib)
    import torch  # 先行加载，避免后续导入出错
    print(f"[UI] Torch loaded: {torch.__version__}, cuda={torch.cuda.is_available()}")
except Exception as _e:
    print(f"[UI] Torch pre-import failed: {_e}")
# 优先从虚拟环境 site-packages 加载 ultralytics，避免本地包遮蔽导致 Torch DLL 错误
import importlib.util, sys, os
_ultra_init = os.path.join(sys.prefix, 'Lib', 'site-packages', 'ultralytics', '__init__.py')
if os.path.exists(_ultra_init):
    spec = importlib.util.spec_from_file_location('ultralytics', _ultra_init)
    _ultra_mod = importlib.util.module_from_spec(spec)
    sys.modules['ultralytics'] = _ultra_mod
    spec.loader.exec_module(_ultra_mod)
    YOLO = getattr(_ultra_mod, 'YOLO')
else:
    from ultralytics import YOLO

# 导入原有的人脸检测函数
from yolo_face_detection import download_face_model, load_font, cv2_add_chinese_text

# DeepFace 兜底支持（延迟按需加载）
HAS_DEEPFACE = False
DeepFace = None

# DeepFace 英文到中文的表情映射，用于统一显示
df_to_cn = {
    'angry': '愤怒',
    'disgust': '厌恶',
    'fear': '恐惧',
    'happy': '高兴',
    'sad': '悲伤',
    'surprise': '惊讶',
    'neutral': '中性'
}
# UI 仪表盘使用的中文表情标签集合（覆盖 YOLO/DeepFace 两端）
EMOTION_LABELS_CN = ['愤怒', '厌恶', '高兴', '中性', '悲伤', '惊讶', '恐惧']

def _load_deepface():
    global HAS_DEEPFACE, DeepFace
    if not HAS_DEEPFACE or DeepFace is None:
        try:
            from deepface import DeepFace as _DF
            DeepFace = _DF
            HAS_DEEPFACE = True
        except Exception as e:
            HAS_DEEPFACE = False
            DeepFace = None
    return HAS_DEEPFACE

# 添加Haar级联人脸检测兜底
class CascadeFaceDetector:
    def __init__(self):
        xml = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.classifier = cv2.CascadeClassifier(xml)
    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.classifier.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        return [(int(x), int(y), int(x + w), int(y + h)) for (x, y, w, h) in faces]

class VideoThread(QThread):
    """视频处理线程，避免UI卡顿"""
    change_pixmap_signal = pyqtSignal(np.ndarray)
    progress_signal = pyqtSignal(int)
    stats_signal = pyqtSignal(dict)
    
    def __init__(self, mode='camera', file_path=None):
        super().__init__()
        self.mode = mode
        self.file_path = file_path
        self.running = True
        self.face_model = None
        self.emotion_model = None
        self.pose_model = None
        self.det_model = None
        self.conf_threshold = 0.5
        self.infer_device = 'cuda:0' if (hasattr(torch, 'cuda') and torch.cuda.is_available() and torch.cuda.device_count() > 0) else 'cpu'

    def set_models(self, face_model, emotion_model, pose_model=None, det_model=None):
        self.face_model = face_model
        self.emotion_model = emotion_model
        if pose_model is not None:
            self.pose_model = pose_model
        if det_model is not None:
            self.det_model = det_model

    def set_conf_threshold(self, value):
        self.conf_threshold = value / 100.0

    def run(self):
        # 加载字体
        font = load_font()

        # 表情标签，优先从模型 names 映射到中文
        emotion_labels = ['愤怒', '厌恶', '高兴', '中性', '悲伤', '惊讶']
        try:
            if self.emotion_model and hasattr(self.emotion_model, 'names'):
                names_dict = self.emotion_model.names
                if isinstance(names_dict, dict) and len(names_dict) >= 6:
                    emotion_labels = [df_to_cn.get(names_dict.get(i, str(i)), names_dict.get(i, str(i))) for i in range(len(names_dict))]
        except Exception:
            pass

        # 初始化视频源
        if self.mode == 'camera':
            cap = cv2.VideoCapture(0)
        else:
            cap = cv2.VideoCapture(self.file_path)

        if not cap.isOpened():
            return

        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.mode == 'video' else 0

        # 图片模式特殊处理
        if self.mode == 'image':
            # 读取单张图片
            ret, frame = cap.read()
            if ret:
                # 人脸检测
                if self.face_model:
                    # 统一构建人脸框列表（支持YOLO与Haar兜底）
                    boxes_data = []
                    if hasattr(self.face_model, 'detect'):
                        for (x1, y1, x2, y2) in self.face_model.detect(frame):
                            boxes_data.append((x1, y1, x2, y2))
                    else:
                        results = self.face_model(frame, device=self.infer_device, conf=self.conf_threshold)
                        for result in results:
                            for box in result.boxes:
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                                boxes_data.append((x1, y1, x2, y2))

                # 处理检测结果
                for (x1, y1, x2, y2) in boxes_data:
                    # 扩大边界框
                    frame_height, frame_width = frame.shape[:2]
                    expand_x = int((x2 - x1) * 0.2)
                    expand_y = int((y2 - y1) * 0.2)

                    x1_expanded = max(0, x1 - expand_x)
                    y1_expanded = max(0, y1 - expand_y)
                    x2_expanded = min(frame_width, x2 + expand_x)
                    y2_expanded = min(frame_height, y2 + expand_y)

                    # 绘制美观的人脸框
                    cv2.rectangle(frame, (x1_expanded, y1_expanded), (x2_expanded, y2_expanded), (0, 255, 0), 2)

                    # 如果有表情识别模型，进行表情识别
                    if self.emotion_model:
                        try:
                            # 提取人脸区域
                            face_roi = frame[y1_expanded:y2_expanded, x1_expanded:x2_expanded]

                            if face_roi.size == 0:
                                continue

                            if getattr(self, 'emotion_model_type', 'yolo') == 'deepface':
                                if not _load_deepface():
                                    raise RuntimeError("DeepFace 未安装或导入失败")
                                analysis = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                                emo_dict = analysis[0]['emotion'] if isinstance(analysis, list) else analysis['emotion']
                                dominant_eng = max(emo_dict, key=emo_dict.get)
                                confidence = float(emo_dict[dominant_eng]) / 100.0 if emo_dict[dominant_eng] > 1 else float(emo_dict[dominant_eng])
                                emotion = df_to_cn.get(dominant_eng, dominant_eng)
                            else:
                                face_roi_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                                face_roi_gray_3ch = cv2.cvtColor(face_roi_gray, cv2.COLOR_GRAY2BGR)
                                emotion_results = self.emotion_model(face_roi_gray_3ch, device=self.infer_device)
                                probs = emotion_results[0].probs.data.tolist()
                                class_id = probs.index(max(probs))
                                confidence = max(probs)
                                emotion = ['愤怒', '厌恶', '高兴', '中性', '悲伤', '惊讶'][class_id]

                            text = f"{emotion}: {confidence:.2f}"
                            if y1_expanded > 40:
                                text_position = (x1_expanded, y1_expanded - 10)
                            else:
                                text_position = (x1_expanded, y2_expanded + 30)
                            cv2_add_chinese_text(frame, text, text_position, (36, 255, 12), load_font(), adjust_position=True)
                        except Exception as e:
                            print(f"处理人脸时出错: {e}")

            # 发送处理后的帧
            self.change_pixmap_signal.emit(frame)

            # 图片处理完成后释放资源
            cap.release()
            return

        # 视频和摄像头模式处理
        # 使用可控退出条件，避免停止时卡死
        while self.running and cap.isOpened() and not self.isInterruptionRequested():
            ret, frame = cap.read()
            if not ret:
                break

            frame_emotions = []
            frame_count += 1
            if self.mode == 'video' and total_frames > 0:
                progress = int((frame_count / total_frames) * 100)
                self.progress_signal.emit(progress)

            # 多模型融合：姿态、人/手机检测、人脸与表情
            students_count = 0
            phone_users_count = 0
            persons = []  # 每个元素: {bbox: (x1,y1,x2,y2), kpts: ndarray or None}
            phone_boxes = []

            # 姿态估计（优先用于统计学生和绘制骨架）
            if self.pose_model:
                try:
                    pose_results = self.pose_model(frame, device=self.infer_device, conf=max(0.15, min(self.conf_threshold, 0.5)))
                    for result in pose_results:
                        boxes = getattr(result, 'boxes', None)
                        kps = getattr(result, 'keypoints', None)
                        if boxes is None:
                            continue
                        kps_xy = getattr(kps, 'xy', None)
                        for i, box in enumerate(boxes):
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                            kp_i = None
                            if kps_xy is not None and i < len(kps_xy):
                                kp_i = kps_xy[i].cpu().numpy()
                            persons.append({'bbox': (x1, y1, x2, y2), 'kpts': kp_i})
                except Exception as e:
                    print(f"[UI] 姿态检测出错: {e}")

            # 通用检测（获取 cell phone 框，同时在未加载姿态时获取 person 框）
            if self.det_model:
                try:
                    det_results = self.det_model(frame, device=self.infer_device, conf=max(0.25, self.conf_threshold))
                    names = getattr(self.det_model, 'names', {})
                    for result in det_results:
                        for box in result.boxes:
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                            cls_id = int(box.cls[0].item()) if hasattr(box, 'cls') else None
                            cls_name = names.get(cls_id, str(cls_id))
                            if cls_name == 'cell phone':
                                phone_boxes.append((x1, y1, x2, y2))
                            elif cls_name == 'person' and not self.pose_model:
                                persons.append({'bbox': (x1, y1, x2, y2), 'kpts': None})
                except Exception as e:
                    print(f"[UI] 通用检测出错: {e}")

            # 统计学生数量（优先使用 person 框）
            students_count = len(persons)

            # 人脸检测与表情识别（用于显示和补充统计）
            face_boxes = []
            if self.face_model:
                try:
                    if hasattr(self.face_model, 'detect'):
                        # Haar 兜底
                        face_boxes = self.face_model.detect(frame)
                    else:
                        # YOLO 人脸
                        results = self.face_model(frame, device=self.infer_device, conf=max(0.25, self.conf_threshold))
                        for result in results:
                            for box in result.boxes:
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                                face_boxes.append((x1, y1, x2, y2))
                except Exception as e:
                    print(f"[UI] 人脸检测出错: {e}")

            # 绘制和表情识别
            frame_h, frame_w = frame.shape[:2]
            for (x1, y1, x2, y2) in face_boxes:
                expand_x = int((x2 - x1) * 0.2)
                expand_y = int((y2 - y1) * 0.2)
                x1e = max(0, x1 - expand_x)
                y1e = max(0, y1 - expand_y)
                x2e = min(frame_w, x2 + expand_x)
                y2e = min(frame_h, y2 + expand_y)
                cv2.rectangle(frame, (x1e, y1e), (x2e, y2e), (0, 255, 0), 2)

                if self.emotion_model:
                    try:
                        face_roi = frame[y1e:y2e, x1e:x2e]
                        if face_roi.size == 0:
                            continue
                        if getattr(self, 'emotion_model_type', 'yolo') == 'deepface':
                            if not _load_deepface():
                                raise RuntimeError("DeepFace 未安装或导入失败")
                            analysis = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                            emo_dict = analysis[0]['emotion'] if isinstance(analysis, list) else analysis['emotion']
                            dominant_eng = max(emo_dict, key=emo_dict.get)
                            confidence = float(emo_dict[dominant_eng]) / 100.0 if emo_dict[dominant_eng] > 1 else float(emo_dict[dominant_eng])
                            emotion = df_to_cn.get(dominant_eng, dominant_eng)
                            frame_emotions.append(emotion)
                        else:
                            face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                            face_gray_3ch = cv2.cvtColor(face_gray, cv2.COLOR_GRAY2BGR)
                            emotion_results = self.emotion_model(face_gray_3ch, device=self.infer_device)
                            probs = emotion_results[0].probs.data.tolist()
                            class_id = probs.index(max(probs))
                            confidence = max(probs)
                            emotion = emotion_labels[class_id]
                            frame_emotions.append(emotion)
                        text = f"{emotion}: {confidence:.2f}"
                        if y1e > 40:
                            text_pos = (x1e, y1e - 35)
                        else:
                            text_pos = (x1e, y2e + 55)
                        frame = cv2_add_chinese_text(frame, text, text_pos, (36, 255, 12), font)
                    except Exception as e:
                        print(f"处理人脸时出错: {e}")

            # 姿态骨架与手机使用判定（改进：人框重叠 + 手腕/脸部近邻）
            phone_users = set()
            kp_edges = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
            for idx, p in enumerate(persons):
                (x1, y1, x2, y2) = p['bbox']
                using_phone = False
                kpts = p.get('kpts')
                person_w = max(1, x2 - x1)
                person_h = max(1, y2 - y1)
                person_diag = (person_w ** 2 + person_h ** 2) ** 0.5
                d_thresh = max(15, int(person_diag * 0.12))
                wrists = []
                face_pts = []
                if kpts is not None:
                    # 手腕关键点 9,10
                    if 9 < len(kpts):
                        wx, wy = kpts[9]
                        if not (np.isnan(wx) or np.isnan(wy)):
                            wrists.append((int(wx), int(wy)))
                    if 10 < len(kpts):
                        wx, wy = kpts[10]
                        if not (np.isnan(wx) or np.isnan(wy)):
                            wrists.append((int(wx), int(wy)))
                    # 面部关键点近邻（鼻/眼）0,1,2
                    for fid in (0, 1, 2):
                        if fid < len(kpts):
                            fx, fy = kpts[fid]
                            if not (np.isnan(fx) or np.isnan(fy)):
                                face_pts.append((int(fx), int(fy)))
                for (px1, py1, px2, py2) in phone_boxes:
                    pcx, pcy = (px1 + px2) // 2, (py1 + py2) // 2
                    # 与 person 框有重叠时才考虑归属
                    ix1, iy1 = max(x1, px1), max(y1, py1)
                    ix2, iy2 = min(x2, px2), min(y2, py2)
                    overlaps = ix1 < ix2 and iy1 < iy2
                    if not overlaps:
                        continue
                    wrist_in_box = any(px1 <= wx <= px2 and py1 <= wy <= py2 for (wx, wy) in wrists)
                    near_wrist = any(((wx - pcx) ** 2 + (wy - pcy) ** 2) ** 0.5 <= d_thresh for (wx, wy) in wrists)
                    near_face = any(((fx - pcx) ** 2 + (fy - pcy) ** 2) ** 0.5 <= int(person_diag * 0.18) for (fx, fy) in face_pts)
                    if wrist_in_box or near_wrist or near_face:
                        using_phone = True
                        break
                if kpts is None and not using_phone:
                    # 无关键点时的回退：与人框重叠即可认为使用手机
                    using_phone = any(max(x1, px1) < min(x2, px2) and max(y1, py1) < min(y2, py2) for (px1, py1, px2, py2) in phone_boxes)

                color = (0, 0, 255) if using_phone else (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                if kpts is not None:
                    kpts_arr = kpts
                    for a, b in kp_edges:
                        if a < len(kpts_arr) and b < len(kpts_arr):
                            xa, ya = int(kpts_arr[a][0]), int(kpts_arr[a][1])
                            xb, yb = int(kpts_arr[b][0]), int(kpts_arr[b][1])
                            if not (np.isnan(xa) or np.isnan(ya) or np.isnan(xb) or np.isnan(yb)):
                                cv2.line(frame, (xa, ya), (xb, yb), (255, 255, 0), 2)
                    for j in range(len(kpts_arr)):
                        xk, yk = int(kpts_arr[j][0]), int(kpts_arr[j][1])
                        if not (np.isnan(xk) or np.isnan(yk)):
                            cv2.circle(frame, (xk, yk), 3, (0, 255, 255), -1)

                if using_phone:
                    phone_users.add(idx)

            phone_users_count = len(phone_users)
            phones_detected = len(phone_boxes)

            # 绘制手机框
            for (px1, py1, px2, py2) in phone_boxes:
                cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 255), 2)
                frame = cv2_add_chinese_text(frame, '手机', (px1, max(0, py1-20)), (0, 255, 255), font)

            # —— 看邻座与交头接耳（纯视觉启发式）——
            look_neighbor_flags = [False] * len(persons)
            whisper_pairs = []
            # 计算每个 person 的中心与行邻居
            centers = []
            for p in persons:
                x1, y1, x2, y2 = p['bbox']
                centers.append(((x1 + x2) // 2, (y1 + y2) // 2, x2 - x1, y2 - y1))

            def head_direction_from_kpts(kpts, person_w):
                """使用 COCO 关键点近似头部朝向：鼻(0)与双眼(1,2)的水平关系。返回 'left'/'right'/'front' 与偏转强度。"""
                try:
                    if kpts is None or len(kpts) < 3:
                        return 'front', 0.0
                    nose_x = float(kpts[0][0])
                    eye_l_x = float(kpts[1][0])
                    eye_r_x = float(kpts[2][0])
                    eyes_avg_x = (eye_l_x + eye_r_x) / 2.0
                    # 鼻子相对双眼中心的水平偏移占人框宽度的比例
                    offset = (nose_x - eyes_avg_x) / max(1.0, float(person_w))
                    # 阈值：偏移超过 ~5% 认为是明显侧头
                    if offset > 0.05:
                        return 'right', offset
                    elif offset < -0.05:
                        return 'left', -offset
                    else:
                        return 'front', abs(offset)
                except Exception:
                    return 'front', 0.0

            # 为每个 person 寻找最近的左右邻居（同排：垂直差小于高度的 0.35）
            neighbors_lr = []  # [(left_idx or None, right_idx or None)]
            for i, ((cx_i, cy_i, w_i, h_i)) in enumerate(centers):
                left_idx = None
                right_idx = None
                min_dx_left = 1e9
                min_dx_right = 1e9
                row_thresh = int(h_i * 0.35)
                for j, ((cx_j, cy_j, w_j, h_j)) in enumerate(centers):
                    if i == j:
                        continue
                    dy = abs(cy_i - cy_j)
                    if dy > row_thresh:
                        continue
                    dx = cx_j - cx_i
                    if dx < 0 and abs(dx) < min_dx_left:
                        min_dx_left = abs(dx)
                        left_idx = j
                    elif dx > 0 and dx < min_dx_right:
                        min_dx_right = dx
                        right_idx = j
                neighbors_lr.append((left_idx, right_idx))

            # 判断看邻座：朝向匹配且水平距离较近
            for i, p in enumerate(persons):
                (x1, y1, x2, y2) = p['bbox']
                person_w = max(1, x2 - x1)
                left_idx, right_idx = neighbors_lr[i]
                dir_label, dir_strength = head_direction_from_kpts(p.get('kpts'), person_w)
                near_thresh = int(person_w * 1.2)
                if dir_label == 'left' and left_idx is not None:
                    cx_i = centers[i][0]
                    cx_j = centers[left_idx][0]
                    if abs(cx_i - cx_j) <= near_thresh and dir_strength >= 0.05:
                        look_neighbor_flags[i] = True
                        # 标注当前人框
                        frame = cv2_add_chinese_text(frame, '看邻座', (x1, max(0, y1 - 24)), (0, 0, 255), font)
                elif dir_label == 'right' and right_idx is not None:
                    cx_i = centers[i][0]
                    cx_j = centers[right_idx][0]
                    if abs(cx_i - cx_j) <= near_thresh and dir_strength >= 0.05:
                        look_neighbor_flags[i] = True
                        frame = cv2_add_chinese_text(frame, '看邻座', (x1, max(0, y1 - 24)), (0, 0, 255), font)

            # 判断交头接耳：相互看对方且相距较近（同排）
            used_pairs = set()
            for i, p in enumerate(persons):
                li, ri = neighbors_lr[i]
                # 若 i 看左邻居且左邻居也看右（指向 i），判为一对
                if look_neighbor_flags[i] and li is not None:
                    j = li
                    lj, rj = neighbors_lr[j]
                    # j 的右邻居为 i 并且 j 的朝向为 right
                    dir_j, _ = head_direction_from_kpts(persons[j].get('kpts'), centers[j][2])
                    if rj == i and dir_j == 'right':
                        pair = tuple(sorted((i, j)))
                        if pair not in used_pairs:
                            used_pairs.add(pair)
                            whisper_pairs.append(pair)
                            # 连接线与标注
                            (cx_i, cy_i, _, _) = centers[i]
                            (cx_j, cy_j, _, _) = centers[j]
                            cv2.line(frame, (cx_i, cy_i), (cx_j, cy_j), (0, 0, 255), 2)
                            mid_x, mid_y = (cx_i + cx_j) // 2, (cy_i + cy_j) // 2
                            frame = cv2_add_chinese_text(frame, '交头接耳', (mid_x, max(0, mid_y - 20)), (255, 0, 0), font)
                # 若 i 看右邻居且右邻居也看左（指向 i），判为一对
                if look_neighbor_flags[i] and ri is not None:
                    j = ri
                    lj, rj = neighbors_lr[j]
                    dir_j, _ = head_direction_from_kpts(persons[j].get('kpts'), centers[j][2])
                    if lj == i and dir_j == 'left':
                        pair = tuple(sorted((i, j)))
                        if pair not in used_pairs:
                            used_pairs.add(pair)
                            whisper_pairs.append(pair)
                            (cx_i, cy_i, _, _) = centers[i]
                            (cx_j, cy_j, _, _) = centers[j]
                            cv2.line(frame, (cx_i, cy_i), (cx_j, cy_j), (0, 0, 255), 2)
                            mid_x, mid_y = (cx_i + cx_j) // 2, (cy_i + cy_j) // 2
                            frame = cv2_add_chinese_text(frame, '交头接耳', (mid_x, max(0, mid_y - 20)), (255, 0, 0), font)

            # 当没有 person 框时，使用人脸数量作为学生数量的近似
            if students_count == 0:
                students_count = len(face_boxes)

            # 当前帧表情统计
            emotion_counts = {k: 0 for k in EMOTION_LABELS_CN}
            for emo in frame_emotions:
                if emo in emotion_counts:
                    emotion_counts[emo] += 1

            # 发送统计数据到 UI
            try:
                self.stats_signal.emit({
                    'students': students_count,
                    'phone': phone_users_count,
                    'phones_detected': phones_detected,
                    'emotions': emotion_counts,
                    'look_neighbor': int(sum(1 for f in look_neighbor_flags if f)),
                    'whisper_pairs': int(len(whisper_pairs)),
                })
            except Exception:
                pass

            # 发送处理后的帧
            self.change_pixmap_signal.emit(frame)

            # 控制帧率
            if self.mode == 'camera':
                cv2.waitKey(1)

        cap.release()

    def stop(self):
        # 非阻塞停止：只发出停止信号，避免 UI 卡死
        self.running = False
        self.requestInterruption()
        # 不调用 self.wait()，由 run 循环自行退出并释放资源


class FaceDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()

        # 设置应用标题和图标
        self.setWindowTitle("端到端的多源信息融合与课堂交互行为分析系统")
        self.setWindowIcon(QIcon(os.path.join(os.path.dirname(__file__), "LOGO.png")))

        # 设置窗口大小
        self.setMinimumSize(1700, 1100)

        # 定义可用的模型路径和名称
        self.model_paths = {
            "综合数据集模型": "runs/classify/datasets_plus_optimized/weights/best.pt",
            "FER2013增强模型": "runs/classify/fer2013_plus_optimized/weights/best.pt",
            "AffectNet模型": "runs/classify/affectnet_optimized/weights/best.pt",
            "我的自定义数据集模型": "runs/classify/my_datasets_optimized/weights/best.pt"
        }

        # 轻量自动发现本地 FER2013 最新权重，避免手动维护路径
        try:
            import glob
            auto_fer = sorted(glob.glob(os.path.join('runs', 'classify', 'fer2013_plus_optimized*', 'weights', 'best.pt')))
            if auto_fer:
                latest = auto_fer[-1]
                default_fer = self.model_paths.get("FER2013增强模型")
                if (not default_fer) or (not os.path.exists(default_fer)) or (os.path.normpath(default_fer) != os.path.normpath(latest)):
                    self.model_paths["FER2013增强模型（自动）"] = latest
        except Exception as e:
            print(f"[UI] 自动发现 FER2013 权重失败: {e}")

        # 初始化UI
        self.init_ui()

        # 初始化模型（延迟到首次开始检测时再加载）
        self.face_model = None
        self.emotion_model = None
        self.emotion_models = {}
        self.emotion_model_type = 'yolo'
        self.pose_model = None
        self.det_model = None

        # 初始化视频线程
        self.video_thread = None

    def init_ui(self):
        # 设置中央窗口部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 创建主垂直布局
        full_layout = QVBoxLayout()
        full_layout.setContentsMargins(10, 10, 10, 10)
        central_widget.setLayout(full_layout)

        # 创建内容水平布局
        content_layout = QHBoxLayout()

        # 创建左侧控制面板
        control_panel = QFrame()
        control_panel.setFrameShape(QFrame.StyledPanel)
        # 去掉最大宽度限制，改为设置合理的最小宽度并允许用户通过分隔条调节
        control_panel.setMinimumWidth(500)
        control_panel.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        control_panel_layout = QVBoxLayout(control_panel)
        # 设置布局边距，特别是增加底部边距
        control_panel_layout.setContentsMargins(30, 30, 30, 40)  # 进一步增加内边距

        # 应用标题（蓝白风） + 品牌LOGO
        title_label = QLabel("人脸检测与表情识别")
        title_label.setAlignment(Qt.AlignCenter)
        title_font = QFont()
        title_font.setPointSize(26)
        title_font.setBold(True)
        title_label.setFont(title_font)
        # 蓝白卡片样式的标题
        title_label.setStyleSheet("""
            padding: 16px;
            margin-top: 10px;
            margin-bottom: 10px;
            font-size: 20px;
            background-color: #F7FAFF;
            border: 1px solid #D8E6F3;
            border-radius: 12px;
            color: #0D47A1;
            font-weight: bold;
            letter-spacing: 1px;
        """)
        # 左侧品牌区：仅展示 LOGO（放大）
        logo_label = QLabel()
        try:
            _logo_path = os.path.join(os.path.dirname(__file__), "LOGO.png")
            _pix = QPixmap(_logo_path)
            if not _pix.isNull():
                logo_label.setPixmap(_pix.scaled(72, 72, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except Exception:
            pass
        logo_label.setFixedSize(76, 76)
        logo_label.setStyleSheet("background: transparent;")
        brand_layout = QHBoxLayout()
        brand_layout.setSpacing(12)
        brand_layout.addWidget(logo_label)
        brand_layout.addStretch()
        control_panel_layout.addLayout(brand_layout)

        # 添加分割线
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        control_panel_layout.addWidget(line)

        # 模式选择组
        mode_group = QGroupBox("检测模式")
        mode_layout = QVBoxLayout()
        mode_layout.setContentsMargins(25, 35, 25, 25)  # 增加内边距
        mode_layout.setSpacing(20)  # 增加控件之间的间距

        # 模式下拉框
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("摄像头实时检测")
        self.mode_combo.addItem("图片文件检测")
        self.mode_combo.addItem("视频文件检测")
        self.mode_combo.currentIndexChanged.connect(self.mode_changed)
        mode_layout.addWidget(self.mode_combo)

        # 文件选择按钮
        self.file_button = QPushButton("选择文件")
        self.file_button.clicked.connect(self.select_file)
        self.file_button.setEnabled(False)
        self.file_button.setStyleSheet("""
            QPushButton {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4A6572, stop:1 #547980);
                padding: 15px;  /* 增加内边距 */
                font-size: 16px;  /* 增加字体大小 */
            }
            QPushButton:hover {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #547980, stop:1 #619199);
            }
            QPushButton:disabled {
                background-color: #555555;
                color: #888888;
            }
        """)
        mode_layout.addWidget(self.file_button)

        # 文件路径显示
        self.file_label = QLabel("未选择文件")
        self.file_label.setWordWrap(True)
        self.file_label.setStyleSheet("font-size: 14px; margin-top: 5px;")  # 增加字体大小
        mode_layout.addWidget(self.file_label)

        mode_group.setLayout(mode_layout)
        control_panel_layout.addWidget(mode_group)

        # 检测参数组
        param_group = QGroupBox("检测参数")
        param_layout = QVBoxLayout()
        param_layout.setContentsMargins(25, 35, 25, 25)  # 增加内边距
        param_layout.setSpacing(20)  # 增加控件之间的间距

        # 添加模型选择下拉框
        model_layout = QVBoxLayout()
        model_label = QLabel("选择表情识别模型:")
        model_label.setStyleSheet("font-size: 15px;")
        self.model_combo = QComboBox()
        for model_name in self.model_paths.keys():
            self.model_combo.addItem(model_name)
        self.model_combo.currentIndexChanged.connect(self.change_emotion_model)
        self.model_combo.setStyleSheet("""
            padding: 10px;
            font-size: 15px;
        """)
        model_layout.addWidget(model_label)
        model_layout.addWidget(self.model_combo)

        # YOLOPRO 快捷按钮
        yolopro_layout = QHBoxLayout()
        self.yolopro_button = QPushButton("YOLOPRO")
        self.yolopro_button.setToolTip("一键切换到训练好的 YOLOPRO 模型")
        self.yolopro_button.clicked.connect(self.use_yolopro_model)
        self.yolopro_button.setStyleSheet("padding: 8px; font-size: 14px;")
        yolopro_layout.addWidget(self.yolopro_button)
        yolopro_layout.addStretch()
        model_layout.addLayout(yolopro_layout)

        param_layout.addLayout(model_layout)

        # 置信度阈值
        conf_layout = QHBoxLayout()
        conf_label = QLabel("置信度阈值:")
        conf_label.setStyleSheet("font-size: 15px;")  # 增加字体大小
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(10, 95)
        self.conf_slider.setValue(50)
        self.conf_slider.setTickPosition(QSlider.TicksBelow)
        self.conf_slider.setTickInterval(10)
        self.conf_slider.valueChanged.connect(self.update_conf_threshold)
        self.conf_value_label = QLabel("0.50")
        self.conf_value_label.setStyleSheet("font-size: 15px;")  # 增加字体大小

        conf_layout.addWidget(conf_label)
        conf_layout.addWidget(self.conf_slider)
        conf_layout.addWidget(self.conf_value_label)
        param_layout.addLayout(conf_layout)

        # 设备选择
        device_layout = QHBoxLayout()
        device_label = QLabel("推理设备:")
        device_label.setStyleSheet("font-size: 15px;")
        self.device_combo = QComboBox()
        self.device_combo.setStyleSheet("padding: 10px; font-size: 15px;")
        self.device_combo.addItem("自动")
        try:
            if hasattr(torch, 'cuda') and torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    name = torch.cuda.get_device_name(i)
                    self.device_combo.addItem(f"GPU{i} | {name}")
        except Exception:
            pass
        self.device_combo.addItem("CPU")
        self.device_combo.currentIndexChanged.connect(self.on_device_changed)
        device_layout.addWidget(device_label)
        device_layout.addWidget(self.device_combo)
        param_layout.addLayout(device_layout)

        param_group.setLayout(param_layout)
        control_panel_layout.addWidget(param_group)

        # 操作按钮组
        action_group = QGroupBox("操作")
        action_layout = QVBoxLayout()
        action_layout.setContentsMargins(25, 35, 25, 25)  # 增加内边距
        action_layout.setSpacing(25)  # 增加控件之间的间距

        # 开始/停止按钮
        self.start_button = QPushButton("开始检测")
        self.start_button.clicked.connect(self.toggle_detection)
        self.start_button.setStyleSheet("""
            QPushButton {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2E8B57, stop:1 #3CB371);
                padding: 22px;  /* 进一步增加内边距 */
                font-size: 20px;  /* 进一步增加字体大小 */
                border-radius: 10px;
            }
            QPushButton:hover {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3CB371, stop:1 #4BC387);
            }
        """)
        action_layout.addWidget(self.start_button)

        # 保存结果按钮
        self.save_button = QPushButton("保存结果")
        self.save_button.clicked.connect(self.save_result)
        self.save_button.setEnabled(False)
        self.save_button.setStyleSheet("""
            QPushButton {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #5F4B8B, stop:1 #7B68EE);
                padding: 18px;  /* 进一步增加内边距 */
                font-size: 18px;  /* 进一步增加字体大小 */
                border-radius: 10px;
            }
            QPushButton:hover {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7B68EE, stop:1 #9370DB);
            }
            QPushButton:disabled {
                background-color: #555555;
                color: #888888;
            }
        """)
        action_layout.addWidget(self.save_button)

        action_group.setLayout(action_layout)
        control_panel_layout.addWidget(action_group)

        # 进度条
        self.progress_group = QGroupBox("处理进度")
        progress_layout = QVBoxLayout()
        progress_layout.setContentsMargins(25, 35, 25, 25)  # 增加内边距
        progress_layout.setSpacing(20)  # 增加控件之间的间距
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        progress_layout.addWidget(self.progress_bar)
        self.progress_group.setLayout(progress_layout)
        self.progress_group.setVisible(False)
        control_panel_layout.addWidget(self.progress_group)

        # 智慧教室功能
        smart_group = QGroupBox("智慧教室")
        smart_layout = QVBoxLayout()
        smart_layout.setContentsMargins(25, 30, 25, 25)
        smart_layout.setSpacing(16)

        # 课堂计时
        time_row = QHBoxLayout()
        time_row.addWidget(QLabel("课堂计时："))
        self.class_time_label = QLabel("00:00:00")
        self.class_time_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        time_row.addWidget(self.class_time_label)
        time_row.addStretch()
        smart_layout.addLayout(time_row)

        # 行为提醒开关
        self.alert_checkbox = QCheckBox("启用行为提醒（系统提示音）")
        self.alert_checkbox.setChecked(False)
        smart_layout.addWidget(self.alert_checkbox)

        # 玩手机比例阈值
        phone_row = QHBoxLayout()
        phone_row.setSpacing(10)
        self.phone_ratio_thresh_label = QLabel("玩手机比例阈值：30%")
        self.phone_ratio_thresh_label.setWordWrap(True)
        self.phone_ratio_thresh_label.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.phone_ratio_thresh_slider = QSlider(Qt.Horizontal)
        self.phone_ratio_thresh_slider.setRange(5, 95)
        self.phone_ratio_thresh_slider.setValue(30)
        self.phone_ratio_thresh_slider.setTickPosition(QSlider.TicksBelow)
        self.phone_ratio_thresh_slider.setTickInterval(5)
        self.phone_ratio_thresh_slider.valueChanged.connect(self.on_phone_ratio_thresh_changed)
        self.phone_ratio_thresh_slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        phone_row.addWidget(self.phone_ratio_thresh_label)
        phone_row.addWidget(self.phone_ratio_thresh_slider)
        smart_layout.addLayout(phone_row)

        # 看邻座人数阈值
        look_row = QHBoxLayout()
        look_row.setSpacing(10)
        self.look_neighbor_thresh_label = QLabel("看邻座人数阈值：2")
        self.look_neighbor_thresh_label.setWordWrap(True)
        self.look_neighbor_thresh_label.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.look_neighbor_thresh_slider = QSlider(Qt.Horizontal)
        self.look_neighbor_thresh_slider.setRange(0, 20)
        self.look_neighbor_thresh_slider.setValue(2)
        self.look_neighbor_thresh_slider.setTickPosition(QSlider.TicksBelow)
        self.look_neighbor_thresh_slider.setTickInterval(2)
        self.look_neighbor_thresh_slider.valueChanged.connect(self.on_look_neighbor_thresh_changed)
        self.look_neighbor_thresh_slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        look_row.addWidget(self.look_neighbor_thresh_label)
        look_row.addWidget(self.look_neighbor_thresh_slider)
        smart_layout.addLayout(look_row)

        # 交头接耳对数阈值
        whisper_row = QHBoxLayout()
        whisper_row.setSpacing(10)
        self.whisper_pairs_thresh_label = QLabel("交头接耳对数阈值：1")
        self.whisper_pairs_thresh_label.setWordWrap(True)
        self.whisper_pairs_thresh_label.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.whisper_pairs_thresh_slider = QSlider(Qt.Horizontal)
        self.whisper_pairs_thresh_slider.setRange(0, 10)
        self.whisper_pairs_thresh_slider.setValue(1)
        self.whisper_pairs_thresh_slider.setTickPosition(QSlider.TicksBelow)
        self.whisper_pairs_thresh_slider.setTickInterval(1)
        self.whisper_pairs_thresh_slider.valueChanged.connect(self.on_whisper_pairs_thresh_changed)
        self.whisper_pairs_thresh_slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        whisper_row.addWidget(self.whisper_pairs_thresh_label)
        whisper_row.addWidget(self.whisper_pairs_thresh_slider)
        smart_layout.addLayout(whisper_row)

        # 事件日志与重置
        self.event_log = QPlainTextEdit()
        self.event_log.setReadOnly(True)
        self.event_log.setMaximumHeight(130)
        self.event_log.setStyleSheet("background:#FAFAFA; border:1px solid #D8E6F3; border-radius:6px; padding:6px; font-size:13px;")
        smart_layout.addWidget(self.event_log)
        btn_row = QHBoxLayout()
        self.reset_stats_button = QPushButton("清空日志/重置计时")
        self.reset_stats_button.clicked.connect(self.reset_smart_stats)
        btn_row.addWidget(self.reset_stats_button)
        self.export_stats_button = QPushButton("导出当前统计")
        self.export_stats_button.clicked.connect(self.export_current_stats)
        btn_row.addWidget(self.export_stats_button)
        smart_layout.addLayout(btn_row)

        smart_group.setLayout(smart_layout)
        # 直接加入分组，整体由左侧滚动区域承载，避免嵌套滚动条
        control_panel_layout.addWidget(smart_group)

        # 添加弹性空间，但不要占用太多空间
        spacer = QWidget()
        spacer.setMinimumHeight(5)
        spacer.setMaximumHeight(10)
        control_panel_layout.addWidget(spacer)

        # 将左侧控制面板放入滚动区域，避免内容过多时垂直挤压
        control_scroll = QScrollArea()
        control_scroll.setWidget(control_panel)
        control_scroll.setWidgetResizable(True)
        control_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        control_scroll.setStyleSheet("QScrollArea { border: 0px; }")
        control_scroll.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Expanding)

        # 创建右侧显示区域
        display_panel = QFrame()
        display_panel.setFrameShape(QFrame.StyledPanel)
        display_layout = QVBoxLayout(display_panel)

        # 图像显示标签
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(900, 650)  # 增加图像显示区域尺寸
        self.image_label.setStyleSheet("""
            background-color: #FFFFFF;
            border-radius: 12px;
            border: 1px solid #D8E6F3;
            padding: 8px;
        """)
        self.image_label.setText("等待开始检测...")
        display_layout.addWidget(self.image_label)

        # 课堂仪表盘
        self.dashboard_group = QGroupBox("课堂仪表盘")
        dash_layout = QGridLayout()
        dash_layout.setContentsMargins(15, 20, 15, 15)
        dash_layout.setSpacing(10)
        # 学生数
        dash_layout.addWidget(QLabel("学生数"), 0, 0)
        self.dash_students_value = QLabel("0")
        dash_layout.addWidget(self.dash_students_value, 0, 1)
        # 检测到手机
        dash_layout.addWidget(QLabel("检测到手机"), 1, 0)
        self.dash_phone_detected_value = QLabel("0")
        dash_layout.addWidget(self.dash_phone_detected_value, 1, 1)
        # 玩手机人数
        dash_layout.addWidget(QLabel("玩手机人数"), 2, 0)
        self.dash_phone_users_value = QLabel("0")
        dash_layout.addWidget(self.dash_phone_users_value, 2, 1)
        # playing手机比例
        dash_layout.addWidget(QLabel("玩手机比例"), 3, 0)
        self.dash_phone_ratio_bar = QProgressBar()
        self.dash_phone_ratio_bar.setRange(0, 100)
        self.dash_phone_ratio_bar.setValue(0)
        dash_layout.addWidget(self.dash_phone_ratio_bar, 3, 1)
        # 看邻座 / 交头接耳
        dash_layout.addWidget(QLabel("疑似看邻座"), 4, 0)
        self.dash_look_neighbor_value = QLabel("0")
        dash_layout.addWidget(self.dash_look_neighbor_value, 4, 1)
        dash_layout.addWidget(QLabel("疑似交头接耳对数"), 5, 0)
        self.dash_whisper_pairs_value = QLabel("0")
        dash_layout.addWidget(self.dash_whisper_pairs_value, 5, 1)
        # 纪律指数
        dash_layout.addWidget(QLabel("纪律指数"), 6, 0)
        self.dash_discipline_bar = QProgressBar()
        self.dash_discipline_bar.setRange(0, 100)
        self.dash_discipline_bar.setValue(100)
        dash_layout.addWidget(self.dash_discipline_bar, 6, 1)
        # 仪表盘不显示情绪百分比，仅保留课堂相关指标
        self.dashboard_group.setLayout(dash_layout)
        display_layout.addWidget(self.dashboard_group)

        # 统计信息标签（简要）
        self.stats_label = QLabel("学生数：0｜玩手机：0")
        self.stats_label.setAlignment(Qt.AlignCenter)
        self.stats_label.setStyleSheet("font-size: 16px; color: #1F2D3D; padding: 6px;")
        display_layout.addWidget(self.stats_label)

        # 使用水平分隔条，允许用户拖拽调整左右区域宽度
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(control_scroll)
        splitter.addWidget(display_panel)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 0)  # 左侧不抢占空间
        splitter.setStretchFactor(1, 1)  # 右侧优先扩展
        # 初始尺寸分配（可根据窗口大小自动调整）
        splitter.setSizes([600, 1000])
        content_layout.addWidget(splitter)

        # 将内容布局添加到主布局
        full_layout.addLayout(content_layout, 1)

        # 设置样式
        self.apply_styles()

    def apply_styles(self):
        # 设置应用整体样式（蓝白主题）
        self.setStyleSheet("""
            QMainWindow {
                background-color: #F2F7FF;
            }
            QLabel {
                color: #1F2D3D;
                font-size: 14px;
            }
            QPushButton {
                background-color: #1E88E5;
                color: white;
                border: none;
                padding: 12px;
                border-radius: 8px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #42A5F5;
            }
            QPushButton:pressed {
                background-color: #1565C0;
            }
            QPushButton:disabled {
                background-color: #AECBFA;
                color: #E3F2FD;
            }
            QComboBox {
                background-color: #FFFFFF;
                color: #1F2D3D;
                border: 1px solid #D8E6F3;
                padding: 10px;
                border-radius: 6px;
                font-size: 15px;
            }
            QComboBox::drop-down { border: none; }
            QComboBox QAbstractItemView {
                background-color: #FFFFFF;
                color: #1F2D3D;
                selection-background-color: #BBDEFB;
            }
            QGroupBox {
                border: 1px solid #D8E6F3;
                border-radius: 10px;
                margin-top: 12px;
                padding-top: 18px;
                font-weight: bold;
                font-size: 16px;
                color: #1F2D3D;
                background-color: #FFFFFF;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 15px;
                padding: 0 8px;
                margin-top: 6px;
            }
            QSlider::groove:horizontal {
                border: 1px solid #D8E6F3;
                height: 12px;
                background: #FFFFFF;
                margin: 2px 0;
                border-radius: 6px;
            }
            QSlider::handle:horizontal {
                background: #1E88E5;
                border: 1px solid #1E88E5;
                width: 20px;
                height: 20px;
                margin: -5px 0;
                border-radius: 10px;
            }
            QSlider::handle:horizontal:hover { background: #42A5F5; }
            QProgressBar {
                border: 1px solid #D8E6F3;
                border-radius: 6px;
                text-align: center;
                color: #1F2D3D;
                font-size: 14px;
                background-color: #FFFFFF;
            }
            QProgressBar::chunk {
                background-color: #1E88E5;
                border-radius: 6px;
            }
            QFrame {
                background-color: #FFFFFF;
                border-radius: 10px;
                border: 1px solid #D8E6F3;
            }
        """)

    def init_models(self):
        try:
            # 下载并加载人脸检测模型（避免阻塞：仅在本地存在时加载）
            face_model_path = download_face_model()
            if os.path.exists(face_model_path):
                self.face_model = YOLO(face_model_path)
            else:
                # 使用Haar级联兜底
                self.face_model = CascadeFaceDetector()
                QMessageBox.information(self, "提示", f"未找到人脸检测权重：{face_model_path}\n已启用Haar级联作为兜底方案。")

            # 加载姿态识别模型（yolo11x-pose.pt）
            pose_path = "yolo11x-pose.pt"
            self.pose_model = YOLO(pose_path) if os.path.exists(pose_path) else None
            if self.pose_model is None:
                print("[UI] 未找到姿态模型 yolo11x-pose.pt，跳过姿态检测")

            # 加载通用检测模型（用于person与cell phone识别）
            det_path = None
            if os.path.exists("yolo11x.pt"):
                det_path = "yolo11x.pt"
            elif os.path.exists("yolo11n.pt"):
                det_path = "yolo11n.pt"
            self.det_model = YOLO(det_path) if det_path else None
            if self.det_model is None:
                print("[UI] 未找到通用检测模型 yolo11x.pt/yolo11n.pt，playing手机与学生人数将回退")

            # 加载表情识别模型
            self.emotion_models = {}
            self.emotion_model = None
            self.emotion_model_type = 'yolo'
            model_loaded = False

            # 尝试加载所有模型
            for model_name, model_path in self.model_paths.items():
                if os.path.exists(model_path):
                    try:
                        self.emotion_models[model_name] = YOLO(model_path)
                        model_loaded = True
                    except Exception as e:
                        print(f"加载模型 {model_name} 失败: {e}")

            # 设置当前使用的模型
            if model_loaded:
                current_model_name = self.model_combo.currentText()
                self.emotion_model = self.emotion_models.get(current_model_name)
                if not self.emotion_model and self.emotion_models:
                    # 如果当前选择的模型不可用，使用第一个可用的模型
                    first_available = list(self.emotion_models.keys())[0]
                    self.emotion_model = self.emotion_models[first_available]
                    # 更新下拉框选择
                    self.model_combo.setCurrentText(first_available)
            else:
                # YOLO 分类权重缺失时，尝试延迟加载 DeepFace 作为兜底
                if _load_deepface():
                    self.emotion_model_type = 'deepface'
                    self.emotion_model = True  # 作为占位标记，表示已启用兜底
                    print("[UI] DeepFace 兜底识别已启用（延迟加载）")
                    QMessageBox.information(self, "提示", "未找到本地表情分类权重，已启用 DeepFace 兜底识别。")
                else:
                    self.emotion_model = None
                    QMessageBox.warning(self, "警告", "未找到任何表情识别模型，将只进行人脸检测")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载模型失败: {str(e)}")
            self.face_model = None
            self.emotion_model = None
            self.emotion_models = {}
            self.emotion_model_type = 'yolo'
            self.pose_model = None
            self.det_model = None

    def change_emotion_model(self):
        """切换表情识别模型"""
        model_name = self.model_combo.currentText()

        # 如果模型已加载，直接使用
        if model_name in self.emotion_models:
            self.emotion_model = self.emotion_models[model_name]
            # 如果视频线程正在运行，更新其模型
            if self.video_thread and self.video_thread.isRunning():
                self.video_thread.set_models(self.face_model, self.emotion_model, self.pose_model, self.det_model)
            return

        # 如果模型未加载，尝试加载
        model_path = self.model_paths.get(model_name)
        if model_path and os.path.exists(model_path):
            try:
                self.emotion_models[model_name] = YOLO(model_path)
                self.emotion_model = self.emotion_models[model_name]
                # 如果视频线程正在运行，更新其模型
                if self.video_thread and self.video_thread.isRunning():
                    self.video_thread.set_models(self.face_model, self.emotion_model)
            except Exception as e:
                QMessageBox.critical(self, "错误", f"加载模型 {model_name} 失败: {str(e)}")
        else:
            QMessageBox.warning(self, "警告", f"模型文件 {model_path} 不存在")

    def use_yolopro_model(self):
        """一键切换到训练好的 YOLOPRO 分类模型"""
        try:
            base_dir = os.path.abspath(os.path.join(os.getcwd(), 'runs', 'classify'))
            candidates = []

            # 首选固定路径 runs/classify/YOLOPRO/weights/best.pt
            fixed_path = os.path.join(base_dir, 'YOLOPRO', 'weights', 'best.pt')
            if os.path.exists(fixed_path):
                candidates.append(fixed_path)

            # 兼容其他训练输出目录，收集可用的 best.pt
            try:
                import glob
                candidates += glob.glob(os.path.join(base_dir, 'fer2013_plus_optimized*', 'weights', 'best.pt'))
                candidates += glob.glob(os.path.join(base_dir, 'fer2013_smoke_gpu*', 'weights', 'best.pt'))
                candidates += glob.glob(os.path.join(base_dir, '*', 'weights', 'best.pt'))
            except Exception:
                pass

            if not candidates:
                QMessageBox.warning(self, "警告", "未找到 YOLOPRO 或任何分类 best.pt 权重")
                return

            # 选择最近修改的权重文件
            candidates = sorted(candidates, key=lambda p: os.path.getmtime(p))
            best_path = candidates[-1]

            # 写入路径并更新下拉框
            self.model_paths['YOLOPRO'] = best_path
            if self.model_combo.findText('YOLOPRO') == -1:
                self.model_combo.addItem('YOLOPRO')
            self.model_combo.setCurrentText('YOLOPRO')

            # 加载模型
            try:
                self.emotion_models['YOLOPRO'] = YOLO(best_path)
                self.emotion_model = self.emotion_models['YOLOPRO']
                self.emotion_model_type = 'yolo'
                if self.video_thread and self.video_thread.isRunning():
                    self.video_thread.set_models(self.face_model, self.emotion_model, self.pose_model, self.det_model)
                QMessageBox.information(self, "提示", f"已切换到 YOLOPRO 模型：\n{best_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"加载 YOLOPRO 失败：{e}")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"YOLOPRO 处理异常：{e}")

    def mode_changed(self):
        """处理模式变更"""
        mode = self.mode_combo.currentIndex()

        # 启用/禁用文件选择按钮
        self.file_button.setEnabled(mode > 0)

        # 重置文件选择
        if mode == 0:  # 摄像头模式
            self.file_label.setText("未选择文件")
            self.selected_file = None

    def select_file(self):
        """选择文件对话框"""
        mode = self.mode_combo.currentIndex()

        if mode == 1:  # 图片模式
            file_filter = "图片文件 (*.jpg *.jpeg *.png)"
        else:  # 视频模式
            file_filter = "视频文件 (*.mp4 *.avi *.mov *.mkv)"

        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择文件", "", file_filter
        )

        if file_path:
            self.selected_file = file_path
            self.file_label.setText(os.path.basename(file_path))

    def update_conf_threshold(self):
        """更新置信度阈值"""
        value = self.conf_slider.value() / 100.0
        self.conf_value_label.setText(f"{value:.2f}")

        # 如果视频线程正在运行，更新其阈值
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.set_conf_threshold(self.conf_slider.value())

    def on_device_changed(self):
        """处理设备选择改变"""
        text = self.device_combo.currentText()
        if text.startswith("GPU"):
            idx = text.split("|")[0].strip().replace("GPU", "")
            idx = idx.strip()
            try:
                gpu_idx = int(idx)
                self.selected_device = f"cuda:{gpu_idx}"
            except Exception:
                self.selected_device = 'cuda:0'
        elif text == "CPU":
            self.selected_device = 'cpu'
        else:  # 自动
            if hasattr(torch, 'cuda') and torch.cuda.is_available() and torch.cuda.device_count() > 0:
                self.selected_device = 'cuda:0'
            else:
                self.selected_device = 'cpu'
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.infer_device = self.selected_device

    def toggle_detection(self):
        """开始/停止检测"""
        if self.video_thread and self.video_thread.isRunning():
            # 停止检测
            self.video_thread.stop()
            self.start_button.setText("开始检测")
            self.save_button.setEnabled(True)
            self.mode_combo.setEnabled(True)
            self.file_button.setEnabled(self.mode_combo.currentIndex() > 0)
            self.model_combo.setEnabled(True)  # 启用模型选择
            self.progress_group.setVisible(False)
            # 停止计时
            if hasattr(self, 'class_timer'):
                self.class_timer.stop()
        elif self.video_thread and not self.video_thread.isRunning() and self.mode_combo.currentIndex() == 1:
            # 图片模式特殊处理：线程可能已经结束但UI状态未更新
            self.start_button.setText("开始检测")
            self.save_button.setEnabled(True)
            self.mode_combo.setEnabled(True)
            self.file_button.setEnabled(True)
            self.model_combo.setEnabled(True)  # 启用模型选择
            self.progress_group.setVisible(False)

            # 清除视频线程引用，允许再次检测同一图片
            self.video_thread = None
        else:
            # 开始检测
            mode = self.mode_combo.currentIndex()

            if mode > 0 and not self.selected_file:
                QMessageBox.warning(self, "警告", "请先选择文件")
                return

            # 首次开始检测时再加载模型，避免程序启动卡顿
            if not self.face_model:
                self.init_models()

            # 若分类模型仍未就绪，强制启用 DeepFace 兜底
            if (not getattr(self, 'emotion_models', {}) or not self.emotion_model) and getattr(self, 'emotion_model_type', 'yolo') != 'deepface':
                # 兜底：设置为 deepface 模式，并在运行期按需导入
                self.emotion_model_type = 'deepface'
                self.emotion_model = True
                print("[UI] 强制启用 DeepFace 兜底识别（运行期导入）")

            if not self.face_model:
                QMessageBox.critical(self, "错误", "人脸检测模型未加载")
                return

            # 如果启用了 deepface 兜底，不再提示“未找到表情模型”
            if not self.emotion_model and getattr(self, 'emotion_model_type', 'yolo') != 'deepface':
                QMessageBox.warning(self, "警告", "表情识别模型未加载，将只进行人脸检测")

            # 设置UI状态
            self.start_button.setText("停止检测")
            self.save_button.setEnabled(False)
            self.mode_combo.setEnabled(False)
            self.file_button.setEnabled(False)
            self.model_combo.setEnabled(False)  # 禁用模型选择

            # 显示进度条（仅视频模式）
            self.progress_group.setVisible(mode == 2)
            self.progress_bar.setValue(0)

            # 创建并启动视频线程
            if mode == 0:  # 摄像头模式
                self.video_thread = VideoThread(mode='camera')
            elif mode == 1:  # 图片模式
                self.video_thread = VideoThread(mode='image', file_path=self.selected_file)
            else:  # 视频模式
                self.video_thread = VideoThread(mode='video', file_path=self.selected_file)

            # 设置模型
            self.video_thread.set_models(self.face_model, self.emotion_model, self.pose_model, self.det_model)
            # 同步表情模型类型（支持 deepface 兜底识别）
            self.video_thread.emotion_model_type = getattr(self, 'emotion_model_type', 'yolo')
            # 设置推理设备（默认自动，用户可选）
            if not hasattr(self, 'selected_device'):
                self.selected_device = 'cuda:0' if (hasattr(torch, 'cuda') and torch.cuda.is_available() and torch.cuda.device_count() > 0) else 'cpu'
            self.video_thread.infer_device = self.selected_device
            self.video_thread.set_conf_threshold(self.conf_slider.value())

            # 连接信号
            self.video_thread.change_pixmap_signal.connect(self.update_image)
            self.video_thread.progress_signal.connect(self.update_progress)
            self.video_thread.stats_signal.connect(self.update_stats)

            # 启动线程
            self.video_thread.start()

            # 启动课堂计时（非图片模式）
            if not hasattr(self, 'class_timer'):
                self.class_timer = QTimer(self)
                self.class_timer.timeout.connect(self.update_class_time)
            self.class_time_seconds = 0
            if mode != 1:
                self.class_timer.start(1000)
            # 清空日志起始提示
            self.event_log.clear()
            self.append_event_log("课堂监测开始")

            # 对于图片模式，需要在线程结束后自动更新UI状态
            if mode == 1:  # 图片模式
                self.video_thread.finished.connect(lambda: self.image_processed_callback())
    def update_image(self, cv_img):
        """更新图像显示"""
        qt_img = self.convert_cv_qt(cv_img)
        self.image_label.setPixmap(qt_img)
        self.current_image = cv_img.copy()

    def update_progress(self, value):
        """更新进度条"""
        self.progress_bar.setValue(value)

    def update_stats(self, stats: dict):
        # 缓存最新统计，便于导出
        self.last_stats = stats.copy()
        students = stats.get('students', 0)
        phone_users = stats.get('phone', 0)
        phones_detected = stats.get('phones_detected', 0)
        emotions = stats.get('emotions', {})
        look_neighbor = stats.get('look_neighbor', 0)
        whisper_pairs = stats.get('whisper_pairs', 0)
        self.stats_label.setText(f"学生数：{students}｜玩手机：{phone_users}")
        # 仪表盘数值
        if hasattr(self, 'dash_students_value'):
            self.dash_students_value.setText(str(students))
        if hasattr(self, 'dash_phone_detected_value'):
            self.dash_phone_detected_value.setText(str(phones_detected))
        if hasattr(self, 'dash_phone_users_value'):
            self.dash_phone_users_value.setText(str(phone_users))
        if hasattr(self, 'dash_phone_ratio_bar'):
            ratio = int(100 * phone_users / max(1, students))
            self.dash_phone_ratio_bar.setValue(ratio)
        if hasattr(self, 'dash_look_neighbor_value'):
            self.dash_look_neighbor_value.setText(str(look_neighbor))
        if hasattr(self, 'dash_whisper_pairs_value'):
            self.dash_whisper_pairs_value.setText(str(whisper_pairs))
        # 纪律指数（简式）：100 - 手机比例*80 - 看邻座*4 - 交头对数*6
        try:
            phone_ratio = (phone_users / max(1, students)) * 100.0
            score = int(max(0.0, 100.0 - min(100.0, phone_ratio * 0.8) - look_neighbor * 4.0 - whisper_pairs * 6.0))
            if hasattr(self, 'dash_discipline_bar'):
                self.dash_discipline_bar.setValue(score)
        except Exception:
            pass

        # 行为提醒（去抖与冷却）
        try:
            if hasattr(self, 'alert_checkbox') and self.alert_checkbox.isChecked():
                now = time.time()
                cooldown = getattr(self, 'alert_cooldown_seconds', 8)
                last = getattr(self, 'alert_last_beep_time', 0.0)
                phone_thresh = getattr(self, 'phone_ratio_thresh_slider', None)
                look_thresh = getattr(self, 'look_neighbor_thresh_slider', None)
                whisper_thresh = getattr(self, 'whisper_pairs_thresh_slider', None)
                phone_ok = False
                look_ok = False
                whisper_ok = False
                if phone_thresh is not None:
                    phone_ratio_val = int((phone_users / max(1, students)) * 100.0)
                    phone_ok = phone_ratio_val >= self.phone_ratio_thresh_slider.value()
                if look_thresh is not None:
                    look_ok = look_neighbor >= self.look_neighbor_thresh_slider.value()
                if whisper_thresh is not None:
                    whisper_ok = whisper_pairs >= self.whisper_pairs_thresh_slider.value()
                if (phone_ok or look_ok or whisper_ok) and (now - last >= cooldown):
                    QApplication.beep()
                    self.alert_last_beep_time = now
                    msg_parts = []
                    if phone_ok:
                        msg_parts.append(f"玩手机比例 {phone_ratio_val}% ≥ 阈值 {self.phone_ratio_thresh_slider.value()}%")
                    if look_ok:
                        msg_parts.append(f"看邻座人数 {look_neighbor} ≥ 阈值 {self.look_neighbor_thresh_slider.value()}")
                    if whisper_ok:
                        msg_parts.append(f"交头接耳对数 {whisper_pairs} ≥ 阈值 {self.whisper_pairs_thresh_slider.value()}")
                    self.append_event_log("提醒：" + "；".join(msg_parts))
        except Exception:
            pass
        # 表情分布更新
        total_faces = sum(emotions.values()) if isinstance(emotions, dict) else 0
        if hasattr(self, 'emotion_bars') and isinstance(self.emotion_bars, dict):
            for label_cn, bar in self.emotion_bars.items():
                val = emotions.get(label_cn, 0)
                perc = int(100 * (val / max(1, total_faces)))
                bar.setValue(perc)

    def update_class_time(self):
        """每秒更新课堂计时显示"""
        self.class_time_seconds = getattr(self, 'class_time_seconds', 0) + 1
        h = self.class_time_seconds // 3600
        m = (self.class_time_seconds % 3600) // 60
        s = self.class_time_seconds % 60
        self.class_time_label.setText(f"{h:02d}:{m:02d}:{s:02d}")

    def append_event_log(self, message: str):
        """追加事件日志（带时间戳，最多保留100行）"""
        ts = time.strftime("%H:%M:%S")
        self.event_log.appendPlainText(f"[{ts}] {message}")
        # 限制行数防止过长
        try:
            text = self.event_log.toPlainText().splitlines()
            if len(text) > 100:
                text = text[-100:]
                self.event_log.setPlainText("\n".join(text))
        except Exception:
            pass

    def reset_smart_stats(self):
        """清空日志并重置课堂计时"""
        self.event_log.clear()
        self.class_time_seconds = 0
        self.class_time_label.setText("00:00:00")
        self.alert_last_beep_time = 0.0

    def on_phone_ratio_thresh_changed(self, val: int):
        self.phone_ratio_thresh_label.setText(f"玩手机比例阈值：{val}%")

    def on_look_neighbor_thresh_changed(self, val: int):
        self.look_neighbor_thresh_label.setText(f"看邻座人数阈值：{val}")

    def on_whisper_pairs_thresh_changed(self, val: int):
        self.whisper_pairs_thresh_label.setText(f"交头接耳对数阈值：{val}")

    def export_current_stats(self):
        """导出当前仪表盘统计为CSV文件"""
        # 组织数据
        stats = getattr(self, 'last_stats', {}) or {}
        students = stats.get('students', 0)
        phone_users = stats.get('phone', 0)
        phones_detected = stats.get('phones_detected', 0)
        look_neighbor = stats.get('look_neighbor', 0)
        whisper_pairs = stats.get('whisper_pairs', 0)
        emotions = stats.get('emotions', {}) or {}
        phone_ratio = 0.0
        try:
            phone_ratio = (phone_users / max(1, students)) * 100.0
        except Exception:
            phone_ratio = 0.0
        # 纪律指数（与仪表一致）
        score = int(max(0.0, 100.0 - min(100.0, phone_ratio * 0.8) - look_neighbor * 4.0 - whisper_pairs * 6.0))

        # 保存对话框
        ts_name = time.strftime("%Y%m%d_%H%M%S")
        default_name = f"ClassSense_stats_{ts_name}.csv"
        save_path, _ = QFileDialog.getSaveFileName(self, "导出当前统计", default_name, "CSV 文件 (*.csv)")
        if not save_path:
            return
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            # 写入CSV
            import csv
            with open(save_path, "w", newline='', encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["时间", time.strftime("%Y-%m-%d %H:%M:%S")])
                writer.writerow(["课堂计时", self.class_time_label.text()])
                writer.writerow(["学生数", students])
                writer.writerow(["玩手机人数", phone_users])
                writer.writerow(["检测到手机数量", phones_detected])
                writer.writerow(["玩手机比例(%)", f"{phone_ratio:.1f}"])
                writer.writerow(["看邻座人数", look_neighbor])
                writer.writerow(["交头接耳对数", whisper_pairs])
                writer.writerow(["纪律指数", score])
                # 情绪分布
                writer.writerow(["情绪分布", "比例(%)"])
                total_faces = sum(emotions.values())
                for label_cn, val in emotions.items():
                    perc = int(100 * (val / max(1, total_faces)))
                    writer.writerow([label_cn, perc])
            self.append_event_log(f"已导出统计到：{save_path}")
        except Exception as e:
            QMessageBox.warning(self, "导出失败", f"保存统计失败：{e}")

    def convert_cv_qt(self, cv_img):
        """将OpenCV图像转换为QPixmap"""
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        p = convert_to_Qt_format.scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
        return QPixmap.fromImage(p)

    def save_result(self):
        """保存当前显示的结果图片"""
        if not hasattr(self, 'current_image'):
            QMessageBox.warning(self, "警告", "没有可保存的结果")
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "保存结果", "", "图片文件 (*.jpg *.png)")
        if file_path:
            try:
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                cv2.imwrite(file_path, self.current_image)
                QMessageBox.information(self, "成功", f"结果已保存至: {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")

    def closeEvent(self, event):
        """窗口关闭事件：安全停止视频线程"""
        if getattr(self, 'video_thread', None) and self.video_thread.isRunning():
            self.video_thread.stop()
        event.accept()

    def image_processed_callback(self):
        """图片模式处理完成后的回调：恢复 UI 状态"""
        self.start_button.setText("开始检测")
        self.save_button.setEnabled(True)
        self.mode_combo.setEnabled(True)
        self.file_button.setEnabled(True)
        self.model_combo.setEnabled(True)
        self.progress_group.setVisible(False)
        # 允许再次检测同一图片
        self.video_thread = None

if __name__ == "__main__":
    app = QApplication(sys.argv)
    # 设置应用样式
    app.setStyle(QStyleFactory.create("Fusion"))
    # 创建并显示主窗口
    window = FaceDetectionApp()
    window.show()
    sys.exit(app.exec_())
