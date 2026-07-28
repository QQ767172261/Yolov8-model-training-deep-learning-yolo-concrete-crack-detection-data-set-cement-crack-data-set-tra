yolov8模型训练深度学习 yolo混凝土裂缝检测数据集 水泥裂缝数据集 裂缝识别数据集的训练及应用  混凝土结构健康监测、裂缝检测、基础设施巡检
@[toc]
以下文字及代码仅供参考学习使用。

| 项目 | 说明 |
|------|------|
| **数据集名称** | 混凝土梁裂缝目标检测数据集 |
| **适用任务** | 混凝土结构健康监测、裂缝检测、基础设施巡检 |
| **适用算法** | YOLO 系列（YOLOv5/v8/v11等）、YOLO格式兼容的目标检测模型 |
| **图像数量** | 约 2,000 张（2K） |
| **图像分辨率** | 1000 × 1000 像素（统一尺寸，便于训练） |
| **图像格式** | JPG 或 PNG（常见为 JPG） |
| **标注格式** | 提供两种格式：<br>• `.txt` 文件（YOLO 格式，归一化坐标）<br>• `.xml` 文件（Pascal VOC 格式） |
| **类别数量** | 1 类：<br>`0: crack`（裂缝） |
| **标签内容** | 每张图像对应一个 `.txt` 和一个 `.xml` 标注文件，包含裂缝的边界框（Bounding Box） |


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1359c7fb2e764c1fa1a2927be3611466.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b455d6e3c89145f0bf17c409be43e4d2.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d03aa577c6cc4a7fb7699bbdd391f2dc.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5b200547278c49a39ad2e4691b84dd81.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2fdc21a1d9244b109d1f6305c6cdc848.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6d1c4b753d5e4ef092cdd980bf5816d6.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e190b267911843d6a123b1e0228d95fe.jpeg)
1
非常好！你提供的 **YOLO 混凝土梁裂缝检测数据集** 非常适合用于结构健康监测、桥梁巡检等场景。下面我将为你提供一个 **从零开始的完整训练流程**，包括：

---

## ✅ 一、环境搭建（从 CUDA 到依赖安装）

### 1. 确认 CUDA 驱动（GPU 加速）

- 打开终端或命令行：
  ```bash
  nvidia-smi
  ```
- 查看 CUDA Version（如 12.1、11.8），用于选择对应的 PyTorch 安装命令。

> ✅ 推荐：CUDA 11.8 或 12.1

---

### 2. 安装 Anaconda（Python 包管理器）

- 下载地址：[https://www.anaconda.com/products/distribution](https://www.anaconda.com/products/distribution)
- 安装完成后，打开 **Anaconda Prompt**（Windows）或终端（Mac/Linux）

---

### 3. 创建 Python 虚拟环境

```bash
# 创建名为 crack-det 的虚拟环境（Python 3.9）
conda create -n crack-det python=3.9

# 激活环境
conda activate crack-det
```

---

### 4. 安装必要依赖

```bash
# 安装 PyTorch（以 CUDA 11.8 为例，根据你的版本调整）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 Ultralytics YOLOv8
pip install ultralytics

# 安装 OpenCV（图像处理）
pip install opencv-python-headless

# 其他工具（可选）
pip install matplotlib pillow tqdm
```

✅ 验证安装：
```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())  # 应输出 True
```

---

## ✅ 二、数据集结构（YOLO 格式）

### 文件目录结构

```
datasets/
└── concrete_crack/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    ├── labels/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── data.yaml
```

### 1. 数据说明

- 图像数量：约 2000 张
- 分辨率：1000×1000（统一，适合训练）
- 标签格式：`.txt`（YOLO 格式），每行：
  ```
  class_id x_center y_center width height  # 归一化 [0,1]
  ```
- 类别：通常为 `crack`（裂缝），即 `class_id = 0`
- 附带 `.xml` 文件可忽略（YOLO 使用 `.txt`）

### 2. 划分数据集（建议比例）

| 集合 | 数量 |
|------|------|
| train | 1400 张 |
| val   | 400 张 |
| test  | 200 张 |

> 你可以使用以下脚本自动划分：

```python
# split_data.py
import os
import random
import shutil
from pathlib import Path

# 路径配置（请修改为你的实际路径）
image_dir = 'path/to/your/images'  # 替换为你的图像文件夹
label_dir = 'path/to/your/labels'  # 替换为你的标签文件夹
output_dir = 'datasets/concrete_crack'

# 创建输出目录
for split in ['train', 'val', 'test']:
    (Path(output_dir) / 'images' / split).mkdir(parents=True, exist_ok=True)
    (Path(output_dir) / 'labels' / split).mkdir(parents=True, exist_ok=True)

# 获取所有图像文件
images = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
random.shuffle(images)

# 划分
n_train = int(0.7 * len(images))
n_val = int(0.2 * len(images))

train_files = images[:n_train]
val_files = images[n_train:n_train+n_val]
test_files = images[n_train+n_val:]

# 复制函数
def copy_files(files, img_dir, lbl_dir, out_img_dir, out_lbl_dir):
    for f in files:
        # 图像
        shutil.copy(os.path.join(img_dir, f), out_img_dir)
        # 标签
        label_file = os.path.splitext(f)[0] + '.txt'
        label_path = os.path.join(lbl_dir, label_file)
        if os.path.exists(label_path):
            shutil.copy(label_path, out_lbl_dir)

copy_files(train_files, image_dir, label_dir, 
           os.path.join(output_dir, 'images', 'train'),
           os.path.join(output_dir, 'labels', 'train'))

copy_files(val_files, image_dir, label_dir, 
           os.path.join(output_dir, 'images', 'val'),
           os.path.join(output_dir, 'labels', 'val'))

copy_files(test_files, image_dir, label_dir, 
           os.path.join(output_dir, 'images', 'test'),
           os.path.join(output_dir, 'labels', 'test'))

print("✅ 数据集划分完成：train=1400, val=400, test=200")
```

---

### 3. 创建 `data.yaml`

在 `datasets/concrete_crack/` 下创建 `data.yaml`：

```yaml
# data.yaml
train: ../datasets/concrete_crack/images/train
val: ../datasets/concrete_crack/images/val
test: ../datasets/concrete_crack/images/test

nc: 1
names: ['crack']
```

---

## ✅ 三、训练代码（调用官方预训练模型）

### 📌 `train.py` —— 完整训练脚本

```python
# train.py
from ultralytics import YOLO
import torch

# 检查 GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# 加载官方预训练模型（推荐使用 yolov8m 或 yolov8l 提升小目标检测能力）
model = YOLO('yolov8m.pt')  # 可选: yolov8s, yolov8l

# 开始训练
results = model.train(
    data='datasets/concrete_crack/data.yaml',  # 数据配置文件
    epochs=150,                                # 训练轮数
    imgsz=1024,                                # 输入尺寸（匹配 1000x1000）
    batch=8,                                   # 批次大小（根据显存调整，16G显卡可用8）
    name='concrete_crack_yolov8m',             # 实验名称
    device=device,                             # 使用 GPU
    workers=4,                                 # 数据加载线程
    optimizer='AdamW',                         # 优化器
    lr0=0.001,                                 # 初始学习率
    weight_decay=0.0005,
    patience=20,                               # 早停
    project='runs/crack',                      # 保存路径
    amp=True,                                  # 自动混合精度
    close_mosaic=10,                           # 最后10轮关闭 Mosaic
    hsv_h=0.015,                               # 色相增强
    hsv_s=0.7,                                 # 饱和度
    hsv_v=0.4,                                 # 明度（增强对比度）
    translate=0.2,
    scale=0.5,
    fliplr=0.5,
    mosaic=1.0,
    degrees=10.0,
)
```

📌 **说明**：
- `imgsz=1024`：匹配你的 1000×1000 图像，避免过度缩放
- `yolov8m`：适合小目标（裂缝细长、不规则）
- `batch=8`：16G 显存推荐值，若显存不足可降为 4

---

## ✅ 四、推理代码（检测新图像）

### 📌 `predict.py`

```python
# predict.py
from ultralytics import YOLO

# 加载训练好的最佳模型
model = YOLO('runs/crack/concrete_crack_yolov8m/weights/best.pt')

# 推理单张图像
results = model.predict(
    source='test_crack.jpg',                   # 输入图像路径
    save=True,                                 # 保存带框图像
    conf=0.3,                                  # 置信度阈值（裂缝建议低阈值）
    iou=0.45,
    show=False,
    project='runs/predict',
    name='crack_test',
    imgsz=1024
)

# 打印结果
for result in results:
    boxes = result.boxes
    print(f"检测到 {len(boxes)} 条裂缝：")
    for box in boxes:
        cls_id = int(box.cls)
        conf = float(box.conf)
        print(f"  裂缝置信度: {conf:.3f}")
```

---

## ✅ 五、评估模型性能

### 📌 `evaluate.py`

```python
# evaluate.py
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/crack/concrete_crack_yolov8m/weights/best.pt')

# 在验证集上评估
metrics = model.val(
    data='datasets/concrete_crack/data.yaml',
    split='val',
    imgsz=1024,
    batch=8,
    conf=0.001,
    iou=0.6,
    device='cuda' if torch.cuda.is_available() else 'cpu'
)

# 输出关键指标
print(f"mAP@0.5:  {metrics.box.map:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map50_95:.4f}")
print(f"Precision: {metrics.box.p:.4f}")
print(f"Recall:    {metrics.box.r:.4f}")
```

---

## ✅ 六、训练结果可视化

训练完成后，查看：

- `runs/crack/concrete_crack_yolov8m/results.png`：训练曲线（loss, mAP）
- `confusion_matrix.png`：是否误检背景为裂缝
- `PR_curve.png`：Precision-Recall 曲线

---


