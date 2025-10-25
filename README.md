# 端到端的多源信息融合与课堂交互行为分析系统

English: End-to-End Multi-Source Information Fusion and Classroom Interaction Behavior Analysis System (aka ClassSense)

![效果图](效果图.png)

一个面向课堂场景的端到端视觉系统，融合人脸检测、表情识别、人体姿态、通用目标（如手机）检测等多源信息，实时分析课堂交互行为与状态，并提供直观的桌面 UI 进行演示与操作。

## 亮点特性
- 多源融合：人脸、表情、姿态、通用目标（person/phone）联合分析
- 三种模式：摄像头实时、图片文件、视频文件；支持进度条与统计面板
- 模型兜底：缺权重时自动启用 Haar 级联（人脸）或 DeepFace（表情）兜底
- 可视化友好：美观人脸框、关键点骨架、手机使用判定、中文标注
- 可扩展：支持在 `runs/classify/…/weights/best.pt` 下替换或新增自训练权重

## 目录与权重
本仓库默认包含部分演示权重：
- 人脸检测：`yolov11n-face.pt`（若缺失则用 Haar 级联兜底）
- 姿态估计：`yolo11x-pose.pt`
- 通用检测：`yolo11x.pt`（优先）或 `yolo11n.pt`
- 表情分类：示例 `runs/classify/…/weights/best.pt`（可在 UI 下拉中选择）

权重放置约定：
- 表情分类权重：`runs/classify/<your_experiment>/weights/best.pt`
- 若存在多个 FER2013 训练结果，UI 会自动发现最新路径并加入选择项

## 环境与安装
推荐 Python 3.10（Windows 10/11）。最小依赖如下：
```bash
pip install -U ultralytics torch torchvision torchaudio opencv-python pyqt5 qdarkstyle numpy
```
可选依赖：
- `deepface`（表情兜底）→ `pip install deepface`
- GPU/CUDA：请安装与你显卡匹配的 PyTorch CUDA 版本

## 快速上手
```bash
cd E:\JC\CLASS\AIwork\ClassSense
python UI.py
```
- 选择检测模式（摄像头/图片/视频），再点击“开始检测”
- 在“检测参数”中选择表情模型、调节置信度阈值
- 界面右侧将显示融合后的检测、骨架与统计信息

## 使用说明（核心逻辑）
- 人脸检测：优先 YOLO，人脸框扩展 20% 边界以提升表情识别稳定性
- 表情识别：优先使用 YOLO 分类权重；若缺失自动启用 DeepFace 兜底
- 姿态估计：绘制关键点与骨架；用于人数统计与行为辅助判断
- 手机使用判定：手腕关键点与 phone 框重叠或与 person 框交并判定
- 统计：学生人数与“使用手机人数”实时更新

## 训练与复现
提供示例脚本：`scripts/train_fer2013_cls.py`
- 数据集示例：`FER-2013/`（按常见 7 类划分）
- 训练输出：`runs/classify/<exp>/weights/best.pt`
- 训练完成后，将 `best.pt` 置于上述路径，UI 下拉中即可选择

## 常见问题
- Invalid device id / 设备错误
  - 原因：某些环境下设备解析与 `CUDA_VISIBLE_DEVICES` 设置不兼容
  - 解决：
    1) 强制 CPU 推理（简单稳妥）：在 `UI.py` 的模型调用处添加 `device='cpu'`
    2) 或修改环境变量：将 `os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')`（空字符串）
    3) 若使用 GPU：请确保安装了匹配版本的 PyTorch CUDA，并使用 `device='cuda:0'`
- 权重缺失提示
  - 人脸：未找到 YOLO 权重时自动使用 Haar 级联
  - 表情：未找到分类权重时自动启用 DeepFace 兜底（需要安装 `deepface`）

## 许可与致谢
- 许可协议：AGPL-3.0（详见仓库 `LICENSE`）
- 致谢：本项目基于 Ultralytics YOLO 生态进行开发与扩展，感谢其开源贡献

## 命名与别名
- 中文名：端到端的多源信息融合与课堂交互行为分析系统
- 英文名：End-to-End Multi-Source Information Fusion and Classroom Interaction Behavior Analysis System
- 产品别名：ClassSense（用于演示与传播）