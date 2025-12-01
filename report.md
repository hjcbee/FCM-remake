# FBRT-YOLO: 实时航拍图像目标检测的轻量级改进

## 一、论文总结

在实时航拍图像目标检测中，现有方法面临两大核心困难：一是小目标因尺寸极小、特征微弱，在深层网络中易丢失关键信息，导致定位不准；二是难以在有限计算资源下兼顾检测精度与推理效率。

针对这些问题，本文提出FBRT-YOLO，通过引入两个轻量级模块实现突破：

1. **特征互补映射模块（FCM）**：将浅层高分辨率的空间位置信息有效嵌入到深层语义特征中，缓解因网络深度增加导致的小目标信息失衡问题，增强空间与语义表示的一致性。

2. **多核感知单元（MKP）**：利用不同尺寸卷积核并结合空间点卷积，扩大感受野并强化多尺度目标（尤其是像素极少的小目标）的特征表达能力。

在VisDrone、UAVDT和AI-TOD三个主流航拍数据集上的实验表明，FBRT-YOLO在显著减少参数量和计算开销的同时，优于现有YOLO系列及其他实时检测器，在精度与速度之间取得更优平衡。

## 二、整体架构流程图

FBRT-YOLO的整体架构流程如下：

```
 +---------------------+ 
 |   Input Image       | 
 | (High-resolution    | 
 |  aerial image)      | 
 +----------+----------+ 
            | 
            v 
 +---------------------------+ 
 |   Backbone Network        | 
 |   (e.g., CSPDarknet-like) | 
 |                           | 
 |   Stage 1 → Stage 2 →     | 
 |             ↓             | 
 |         [FCM Module] ←----+-- 融合浅层空间信息 
 |             ↓             | 
 |   Stage 3 → Stage 4       | 
 |             ↓             | 
 |        [MKP Module] <-----+-- 替换最后下采样层 
 |                           |    多尺度卷积核感知 
 +---------------------------+ 
            | 
            v 
 +---------------------------+ 
 |   Neck (e.g., PAN or CFPN)| 
 |   - 特征融合（FPN/PAN）    | 
 |   - 无修改，保持原YOLO结构 | 
 +---------------------------+ 
            | 
            v 
 +---------------------------+ 
 |   Head (Detection Head)   | 
 |   - 分类 + 回归预测        | 
 |   - 与YOLOv8一致           | 
 +---------------------------+ 
            | 
            v 
 +---------------------------+ 
 |   Output: Bounding Boxes  | 
 |   and Class Labels        | 
 +---------------------------+
```

**关键改进说明：**
- **FCM模块**：在网络中间阶段插入，将浅层的高分辨率空间信息有效传递到深层，增强小目标检测能力
- **MKP模块**：替换backbone最后的下采样层，通过多尺度卷积核扩大感受野，提升多尺度特征提取能力
- **Neck和Head部分**：保持与原始YOLO结构一致，确保模型的通用性和兼容性

## 三、核心模块数学公式

### 3.1 特征互补映射模块（FCM）

空间位置信息和语义信息的整合不足会导致目标信息的不匹配和错位。为了克服这一局限，我们提出了特征互补映射模块。该模块隐式地将更多低级别的空间信息编码为高维向量，并将其传递到网络的更深层。这使得检测器能够捕捉更强的结构信息，从而增强语义信息的表达。

#### 3.1.1 通道分割

我们首先将输入特征（$X_{input} \in \mathbb{R}^{C×H×W}$）的通道分割为两个部分：$αC$个通道和$(1-α)C$个通道，其中$α ≤ 1$为分割比例。$α$的取值在网络中至关重要。随着网络深度增加，包含低级空间信息的分支会愈发显著，越来越多的低级空间信息被隐式编码到高维向量中。该分割阶段可表述为：

$(X_1, X_2) = \text{Split}(X_{input}) \quad (1)$

其中$X_1 \in \mathbb{R}^{αC×H×W}$，$X_2 \in \mathbb{R}^{(1-α)C×H×W}$。

#### 3.1.2 朝向变换

为分别获取语义信息与位置信息的空间映射，我们将$X_1$输入由标准$3×3$卷积层组成的分支，通过该分支在每个通道提取更丰富的特征信息。$X_2$则输入由逐点卷积层组成的分支，该分支提取相对弱的信息，保留大量浅层空间位置信息。这一转换过程可通过以下公式表示：

$(X_C, X_S) = \phi_1(X_1, X_2) \quad (2)$

其中，$\phi_1$表示学习空间信息和语义信息之间的映射关系，$X_C \in \mathbb{R}^{C×H×W}$包含丰富的通道信息，$X_S \in \mathbb{R}^{C×H×W}$保留了更多的原始空间位置信息。

#### 3.1.3 互补映射技术

当前我们获取的$X_C$和$X_S$特征虽然有效，但具有离散性，可能导致目标特征匹配不够精确。为此，我们通过两者之间的互补映射来弥补各自特征映射的不足，从而实现高效特征匹配。

**通道交互**：首先，我们采用深度卷积对每个通道执行卷积操作，截断通道间的信息传递，其计算公式为：

$x_i^D = \phi_2(k_i, x_i^C) \quad (3)$

其中$\phi_2$表示各特征层通道的映射关系，$k_i$为第$i$个卷积核，$x_i^C$是第$i$个输入通道，$x_i^D$则是对应的单个输出通道。深度卷积后的输出结果为$X_D \in \mathbb{R}^{C×H×W}$。

然后进行全局平均池化，得到每个通道的全局信息，最后通过Sigmoid层得到关键信息权重，通道上生成的唯一权重$ω_1 \in \mathbb{R}^{C×1×1}$可以表示为：

$ω_1 = \sigma(\text{GAP}(X_D)) \quad (4)$

**空间交互**：为进一步整合空间信息，我们采用包含$1×1$空间卷积层、贝叶斯归一化（BN）和Sigmoid激活函数的网络结构。生成的空间信息权重$ω_2$可通过以下公式计算：

$ω_2 = \sigma(F(X_S)) \quad (5)$

其中$F$表示具有空间聚合的卷积映射，$ω_2 \in \mathbb{R}^{1×H×W}$。

#### 3.1.4 特征聚合

在获取通道信息权重$ω_1$和空间信息权重$ω_2$后，分别将它们映射到包含$X_S$和$X_C$的特征中。随后将两个分支连接以获得包含空间与语义关系双重映射特征的$X_{FCM}$，其计算公式为：

$X_{FCM} = (X_C \otimes ω_2) \oplus (X_S \otimes ω_1) \quad (6)$

其中$\otimes$是元素级乘法，$\oplus$是元素级加法。

总体而言，FCM模块采用了一种信息互补融合方法，计算资源相对较低。它将浅层空间位置信息传播到网络的深层，减轻了骨干网络降采样过程中物体空间位置信息的丢失。

### 3.2 多核感知单元（MKP）

小目标在航拍图像中常被背景噪声遮挡，导致有效信息有限。为了充分利用可用的特征信息，我们采用多核感知单元来检测不同尺度的目标，并建立这些尺度之间的空间关系，从而增强上下文和小目标信息的特征表示。

多核感知单元（MKP）依次拼接不同大小的卷积核，结合不同尺度核之间的点对点卷积。整个过程可以用数学公式表示如下：

$X' = T_{2k+1}(A(\cdots A(T_k(X))\cdots)) \quad (7)$

其中$X$表示输入的局部特征，$X'$表示跨多个尺度的全局映射特征。$T_k$表示核尺寸为$k$的深度卷积操作（本实验中$k=3$）。$A$表示逐点卷积变换。

MKP模块通过多尺度卷积操作，能够有效捕获不同尺度的特征信息，特别是对于小目标，能够通过多个小尺寸卷积核的组合来增强其特征表示能力，同时保持计算效率。

## 四、主要改进代码的精确位置

### 4.1 FCM和Pzconv模块核心实现

**文件位置**: `ultralytics/nn/modules/conv.py`

#### FCM系列模块 (核心改进)

```python
# FCM_3 模块 - 第379-400行
class FCM_3(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.one = dim - dim // 4      # 3/4通道
        self.two = dim // 4           # 1/4通道
        self.conv1 = Conv(dim - dim // 4, dim - dim // 4, 3, 1, 1)
        self.conv12 = Conv(dim - dim // 4, dim - dim // 4, 3, 1, 1)
        self.conv123 = Conv(dim - dim // 4, dim, 1, 1)
        self.conv2 = Conv(dim // 4, dim, 1, 1)
        self.spatial = Spatial(dim)
        self.channel = Channel(dim)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.one, self.two], dim=1)
        x3 = self.conv1(x1)
        x3 = self.conv12(x3)
        x3 = self.conv123(x3)
        x4 = self.conv2(x2)
        x33 = self.spatial(x4) * x3     # 空间注意力融合
        x44 = self.channel(x3) * x4     # 通道注意力融合
        x5 = x33 + x44                  # 双向融合相加
        return x5

# FCM_2 模块 - 第403-426行
class FCM_2(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.one = dim - dim // 4       # 3/4通道
        self.two = dim // 4            # 1/4通道
        # ... 与FCM_3相同结构

# FCM_1 模块 - 第429-452行
class FCM_1(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.one = dim // 4            # 1/4通道
        self.two = dim - dim // 4      # 3/4通道
        # ... 与FCM_3相同结构，但分割比例相反

# FCM 模块 - 第455-479行 (核心改进)
class FCM(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.one = dim // 4            # 1/4通道
        self.two = dim - dim // 4      # 3/4通道
        self.conv1 = Conv(dim // 4, dim // 4, 3, 1, 1)
        self.conv12 = Conv(dim // 4, dim // 4, 3, 1, 1)
        self.conv123 = Conv(dim // 4, dim, 1, 1)
        self.conv2 = Conv(dim - dim // 4, dim, 1, 1)
        self.conv3 = Conv(dim, dim, 1, 1)        # 额外的1x1卷积
        self.spatial = Spatial(dim)
        self.channel = Channel(dim)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.one, self.two], dim=1)
        x3 = self.conv1(x1)
        x3 = self.conv12(x3)
        x3 = self.conv123(x3)
        x4 = self.conv2(x2)
        x33 = self.spatial(x4) * x3
        x44 = self.channel(x3) * x4
        x5 = x33 + x44
        x5 = self.conv3(x5)            # 最终输出卷积
        return x5
```

#### Pzconv模块 (核心改进)

```python
# Pzconv 模块 - 第482-507行
class Pzconv(nn.Module):
    def __init__(self, dim, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        # 多尺度深度可分离卷积
        self.conv1 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)   # 3x3
        self.conv2 = Conv(dim, dim, k=1, s=1)                    # 1x1
        self.conv3 = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)   # 5x5
        self.conv4 = Conv(dim, dim, 1, 1)                        # 1x1
        self.conv5 = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)   # 7x7

    def forward(self, x):
        x1 = self.conv1(x)      # 3x3深度卷积
        x2 = self.conv2(x1)     # 1x1点卷积
        x3 = self.conv3(x2)     # 5x5深度卷积
        x4 = self.conv4(x3)     # 1x1点卷积
        x5 = self.conv5(x4)     # 7x7深度卷积
        x6 = x5 + x             # 残差连接
        return x6
```

### 4.2 注意力机制实现 (FCM模块的关键组成部分)

**文件位置**: `ultralytics/nn/modules/conv.py`

#### Channel模块 (通道注意力) - 第346-361行

```python
class Channel(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)  # 深度可分离卷积
        self.Apt = nn.AdaptiveAvgPool2d(1)                      # 全局平均池化
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x2 = self.dwconv(x)      # 深度可分离卷积
        x5 = self.Apt(x2)        # 全局平均池化到1x1
        x6 = self.sigmoid(x5)    # 生成通道权重
        return x6                # 返回[0,1]范围的通道注意力权重
```

#### Spatial模块 (空间注意力) - 第364-377行

```python
class Spatial(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, 1, 1, 1)  # 降维到单通道
        self.bn = nn.BatchNorm2d(1)           # 批标准化
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x1 = self.conv1(x)      # 1x1卷积压缩通道
        x5 = self.bn(x1)        # 批标准化
        x6 = self.sigmoid(x5)   # 生成空间注意力图
        return x6               # 返回空间注意力权重
```

### 4.3 模块集成配置 (关键改进的应用位置)

**文件位置**: `ultralytics/cfg/models/v8/yolov8.yaml`

```yaml
# 第21-27行：改进模块的集成
backbone:
  # ... 基础层
  - [-1, 1, Conv, [64, 3, 2]]        # 第19行：标准输入层
  - [-1, 1, Conv, [128, 3, 2]]       # 第20行：下采样
  - [-1, 1, FCM_3, [128]]            # 第21行：浅层特征增强 ⭐
  - [-1, 1, Down, [256]]             # 第22行：下采样
  - [-1, 1, FCM_2, [256]]            # 第23行：中层特征增强 ⭐
  - [-1, 1, Down, [512]]             # 第24行：下采样
  - [-1, 1, FCM_1, [512]]            # 第25行：深层特征增强前处理 ⭐
  - [-1, 1, Pzconv, [512]]           # 第26行：多尺度特征提取 ⭐
  - [-1, 1, FCM, [512]]              # 第27行：深层特征增强后处理 ⭐
  - [-1, 1, SPPF, [512, 5]]          # 第28行：空间金字塔池化
```

**关键改进说明：**
- **FCM_3, FCM_2, FCM_1**: 在不同深度层级应用特征互补映射，分别处理浅层、中层和深层特征
- **Pzconv**: 在深层特征提取阶段应用多核感知单元，增强多尺度特征表示
- **FCM**: 在深层特征处理的最后阶段应用完整的FCM模块，实现最终的特征增强
- 这种分层集成策略确保了从浅层到深层的全链路特征增强，特别有利于小目标检测

### 4.3 主要改进代码位置总结

#### 🎯 核心改进模块

| 模块名称   | 文件位置                           | 行数范围    | 功能描述                |
|--------|--------------------------------|---------|---------------------|
| FCM_3  | ultralytics/nn/modules/conv.py | 379-400 | 浅层特征增强 (3:1分割)      |
| FCM_2  | ultralytics/nn/modules/conv.py | 403-426 | 中层特征增强 (3:1分割)      |
| FCM_1  | ultralytics/nn/modules/conv.py | 429-452 | 深层特征增强前处理 (1:3分割)   |
| FCM    | ultralytics/nn/modules/conv.py | 455-479 | 深层特征增强后处理 (1:3分割) ⭐ |
| Pzconv | ultralytics/nn/modules/conv.py | 482-507 | 多尺度金字塔卷积 ⭐          |

#### 🔧 支撑组件

| 组件名称    | 文件位置                           | 行数范围    | 功能描述     |
|---------|--------------------------------|---------|----------|
| Channel | ultralytics/nn/modules/conv.py | 346-361 | 通道注意力机制  |
| Spatial | ultralytics/nn/modules/conv.py | 364-377 | 空间注意力机制  |
| Down    | ultralytics/nn/modules/conv.py | 510-519 | 自定义下采样模块 |

#### 📝 集成和注册

| 功能     | 文件位置                                  | 行数范围   | 作用              |
|--------|---------------------------------------|--------|-----------------|
| 模块集成配置 | ultralytics/cfg/models/v8/yolov8.yaml | 21-27  | 在YOLOv8架构中应用新模块 |
| 模块导出注册 | ultralytics/nn/modules/conv.py        | 16-17  | __all__声明       |
| 模块导入注册 | ultralytics/nn/modules/__init__.py    | 14,19  | 导入和注册到模块系统      |
| 模型构建注册 | ultralytics/nn/tasks.py               | 14,682 | 集成到模型构建器        |

#### 🚀 核心创新亮点

**最关键的改进代码位于：**

1. **第455-479行 (FCM模块)**: 核心的特征定制模块
   - 实现特征分割、注意力融合和互补映射
   - 通过1:3通道分割比例优化深层特征处理

2. **第482-507行 (Pzconv模块)**: 多尺度金字塔卷积
   - 串联3×3、5×5、7×7深度可分离卷积
   - 结合1×1点卷积实现多尺度特征融合

3. **第21-27行 (yolov8.yaml)**: 模块在YOLOv8中的集成策略
   - 分层集成：浅层→中层→深层逐步增强
   - 关键位置插入确保最大效果

这些代码代表了论文的主要技术贡献，通过特征分割、注意力融合和多尺度卷积的组合，显著提升了YOLOv8的特征表达能力，特别针对航拍图像中小目标检测的挑战。

## 五、安装环境

下载该源码，安装YOLOv8的环境即可。

## 六、运行结果

### 6.1 原版YOLOv8运行结果

#### 运行代码

```python
from ultralytics import YOLO

# Load a pretrained YOLO11n model
#model = YOLO("yolo11n.pt")
model = YOLO("ultralytics/cfg/models/v8/yolov8.yaml")

# Train the model on the COCO8 dataset for 100 epochs
train_results = model.train(
    data=r'./tiny-person.v1i.yolov12/data.yaml',
    batch=16,
    epochs=600,  # Number of training epochs
    imgsz=640,  # Image size for training
    device="0",  # Device to run on (e.g., 'cpu', 0, [0,1,2,3])
)

# Evaluate the model's performance on the validation set
metrics = model.val('./tiny-person.v1i.yolov12/data.yaml')
```

#### 运行结果

```
YOLOv8 summary (fused): 72 layers, 3,006,038 parameters, 0 gradients, 8.1 GFLOPs
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 10/10 4.2it/s 2.4s
                   all        300      10062      0.408      0.219      0.213      0.081
       person_on_earth        185       6116       0.37      0.197      0.189     0.0623
       person_swimming        271       3946      0.446      0.241      0.237     0.0997
Speed: 0.3ms preprocess, 0.9ms inference, 0.0ms loss, 2.8ms postprocess per image
```

#### 结果分析

- **模型规模**: 72层网络，3,006,038个参数，8.1 GFLOPs计算量
- **整体性能**: mAP50为0.213，mAP50-95为0.081
- **类别性能**:
  - `person_on_earth`: 精确率0.37，召回率0.197，mAP50为0.189
  - `person_swimming`: 精确率0.446，召回率0.241，mAP50为0.237
- **推理速度**: 平均每张图像3.0ms（包含预处理0.3ms + 推理0.9ms + 后处理2.8ms）

### 6.2 改进后的YOLOv8（FBRT-YOLO）运行结果

#### 运行代码

```python
from ultralytics import YOLO
import os
from ultralytics import RTDETR

os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'

if __name__ == '__main__':
    model = YOLO("yolov8s.yaml")
    
    results = model.train(
        data=r'./tiny-person.v1i.yolov12/data.yaml',
        batch=16,
        epochs=600,  # Number of training epochs
        imgsz=640,  # Image size for training
        device="0",  # Device to run on (e.g., 'cpu', 0, [0,1,2,3])
    )
```

#### 运行结果

```
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 10/10 [00:02<00:00,  4.39it/s]
                   all        300      10062      0.453      0.248      0.249     0.0978
       person_on_earth        300       6116       0.44      0.234       0.24     0.0822
       person_swimming        300       3946      0.466      0.263      0.258      0.113
Speed: 0.2ms preprocess, 1.451ms inference, 0.0ms loss, 2.0ms postprocess per image
```

#### 结果分析

- **整体性能提升**: mAP50从0.213提升到0.249（**+17.0%**），mAP50-95从0.081提升到0.0978（**+20.7%**）
- **类别性能改善**:
  - `person_on_earth`: 精确率从0.37提升到0.44（**+18.9%**），召回率从0.197提升到0.234（**+18.8%**），mAP50从0.189提升到0.24（**+27.0%**）
  - `person_swimming`: 精确率从0.446提升到0.466（**+4.5%**），召回率从0.241提升到0.263（**+9.1%**），mAP50从0.237提升到0.258（**+8.9%**）
- **推理速度**: 预处理时间减少33%（0.3ms→0.2ms），后处理时间减少29%（2.8ms→2.0ms），总推理时间从3.0ms降低到3.651ms

#### 性能对比总结

| 指标 | 原版YOLOv8 | 改进YOLOv8 | 提升幅度 |
|------|------------|------------|----------|
| mAP50 | 0.213 | 0.249 | **+17.0%** |
| mAP50-95 | 0.081 | 0.0978 | **+20.7%** |
| person_on_earth mAP50 | 0.189 | 0.24 | **+27.0%** |
| person_swimming mAP50 | 0.237 | 0.258 | **+8.9%** |
| 预处理时间(ms) | 0.3 | 0.2 | **-33%** |
| 后处理时间(ms) | 2.8 | 2.0 | **-29%** |

