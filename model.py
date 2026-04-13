import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights, resnet18, ResNet18_Weights
from torchvision.models import vgg16, VGG16_Weights

# 低级特征提取器模型类
class LowLevelFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        # 第一个卷积层，输入通道为 1，输出通道为 16，卷积核大小为 5，填充为 2
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=5, padding=2)
        # GELU 激活函数
        self.gelu1 = nn.GELU()
        # LayerNorm 层，对卷积层的输出进行归一化
        self.ln1 = nn.LayerNorm([16, 224, 224])

        # 添加 Dropout 层
        self.dropout = nn.Dropout(0.5)

        # 第二个卷积层，输入通道为 16，输出通道为 32，卷积核大小为 5，填充为 2
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=5, padding=2)
        self.gelu2 = nn.GELU()
        self.ln2 = nn.LayerNorm([32, 224, 224])

        # 第三个卷积层，输入通道为 32，输出通道为 64，卷积核大小为 3，填充为 1
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.gelu3 = nn.GELU()
        self.ln3 = nn.LayerNorm([64, 224, 224])

        # 全局平均池化层，将卷积特征转换为一维向量
        self.gap = nn.AdaptiveAvgPool2d((1, 1))


    def forward(self, x):
        # 第一个卷积层 -> GELU 激活 -> LayerNorm
        x = self.ln1(self.gelu1(self.conv1(x)))
        x = self.dropout(x)
        # 第二个卷积层 -> GELU 激活 -> LayerNorm
        x = self.ln2(self.gelu2(self.conv2(x)))
        # 第三个卷积层 -> GELU 激活 -> LayerNorm
        x = self.ln3(self.gelu3(self.conv3(x)))
        # 全局平均池化
        x = self.gap(x)
        # 将张量展平为一维向量
        x = x.view(x.size(0), -1)
        return x

class ResNet50LowLevelFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        # 使用 ImageNet 预训练的 ResNet50 模型
        self.resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
        # 修改第一个卷积层以处理单通道输入
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # 保留前几个层作为低级特征提取器（通常是 layer1 和 layer2）
        self.features = nn.Sequential(
            self.resnet.conv1,
            self.resnet.bn1,
            self.resnet.relu,
            self.resnet.maxpool,
            self.resnet.layer1,  # 低级特征：边缘、纹理
            self.resnet.layer2  # 中级特征：局部结构
        )
        # 全局平均池化层
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        # 通过 ResNet50 的低级特征层
        x = self.features(x)
        # 全局平均池化
        x = self.gap(x)
        # 展平为一维向量
        x = x.view(x.size(0), -1)
        return x

class VGGLowLevelFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        # 使用 ImageNet 预训练的 VGG16 模型
        self.vgg = vgg16(weights=VGG16_Weights.DEFAULT)
        # 修改 VGG 的第一个卷积层，使其输入通道为 1
        self.vgg.features[0] = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        # 去掉 VGG 的分类器部分
        self.vgg = nn.Sequential(*list(self.vgg.features.children())[:-1])
        # 全局平均池化层，将卷积特征转换为一维向量
        self.gap = nn.AdaptiveAvgPool2d((1, 1))


    def forward(self, x):
        # 通过 VGG 提取特征
        x = self.vgg(x)
        # 全局平均池化
        x = self.gap(x)
        # 将张量展平为一维向量
        x = x.view(x.size(0), -1)

        return x
class ResNet18LowLevelFeatureExtractor(nn.Module):
    def __init__(self,output_dim=128):
        super().__init__()
        # 使用 ImageNet 预训练的 ResNet18 模型
        self.resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        # 修改 ResNet 的第一个卷积层，使其输入通道为 1
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # 保留前几个层作为低级特征提取器（通常是 layer1 和 layer2）
        self.features = nn.Sequential(
            self.resnet.conv1,
            self.resnet.bn1,
            self.resnet.relu,
            self.resnet.maxpool,
            self.resnet.layer1,  # 低级特征：边缘、纹理
            self.resnet.layer2  # 中级特征：局部结构
        )
        # 全局平均池化层
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.output_dim=output_dim

    def forward(self, x):
        # 通过 ResNet18 的低级特征层
        x = self.features(x)
        # 全局平均池化
        x = self.gap(x)
        # 展平为一维向量
        x = x.view(x.size(0), -1)
        return x

# 高级特征提取器模型类
class HigherLevelFeatureExtractor(nn.Module):
    def __init__(self,output_dim=512):
        super().__init__()
        # 使用 ImageNet 预训练的 ResNet50 模型
        self.resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        # 修改 ResNet 的第一个卷积层，使其输入通道为 1
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # 去掉 ResNet 的最后一层全连接层
        self.resnet = nn.Sequential(*list(self.resnet.children())[:-1])
        # Transformer 编码层
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=512, nhead=8, batch_first=True),
            num_layers=1
        )
        self.dropout = nn.Dropout(0.5)
        # 全连接层，输入维度为 2048，输出维度为 1
        self.fc = nn.Linear(512, 1)
        # 归一化层
        self.norm = nn.LayerNorm(512)
        self.output_dim=output_dim

    def forward(self, x):
        # 通过 ResNet 提取特征
        x = self.resnet(x)
        # 将张量展平为一维向量
        x = x.view(x.size(0), -1)
        # 保存残差
        residual = x
        # 归一化
        x = self.norm(x)
        # 调整维度以适应 Transformer 输入
        x = x.unsqueeze(1)
        # 通过 Transformer 编码层
        x = self.transformer(x)
        # 去掉多余的维度
        x = x.squeeze(1)
        # 残差连接
        x = x + residual
        #加入正则化
        x = self.dropout(x)

        return x


# 特征融合模型类
class FeatureFusion(nn.Module):
    def __init__(self, fusion_type='cat'):
        super().__init__()
        # 特征提取器
        self.low_level_extractor = ResNet18LowLevelFeatureExtractor(output_dim=128)
        self.high_level_extractor = HigherLevelFeatureExtractor(output_dim=512)

        # 验证融合类型是否有效
        assert fusion_type in ['cat', 'add', 'max'], "融合类型必须是 'cat', 'add' 或 'max'"
        self.fusion_type = fusion_type

        # 根据融合类型配置网络结构
        if self.fusion_type == 'cat':
            # 拼接融合需要投影到相同维度
            self.low_proj = nn.Linear(128, 256)
            self.high_proj = nn.Linear(512, 256)
            fusion_dim = 512  # 256+256
        elif self.fusion_type == 'add':
            # 相加融合需要投影到相同维度
            self.low_proj = nn.Linear(128, 256)
            self.high_proj = nn.Linear(512, 256)
            fusion_dim = 256
        else:  # max融合
            # max融合需要投影到相同维度
            self.low_proj = nn.Linear(128, 256)
            self.high_proj = nn.Linear(512, 256)
            fusion_dim = 256

        # 融合后的全连接层
        self.fc_layers = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        # 提取特征
        low_feat = self.low_level_extractor(x)  # [batch, 128]
        high_feat = self.high_level_extractor(x)  # [batch, 512]

        # 投影特征
        low_proj = self.low_proj(low_feat)  # [batch, 256]
        high_proj = self.high_proj(high_feat)  # [batch, 256]

        # 根据融合类型融合特征
        if self.fusion_type == 'cat':
            fused = torch.cat([low_proj, high_proj], dim=1)  # [batch, 512]
        elif self.fusion_type == 'add':
            fused = low_proj + high_proj  # [batch, 256]
        else:  # max
            fused = torch.maximum(low_proj, high_proj)  # [batch, 256]

        # 通过全连接层
        output = self.fc_layers(fused)
        return output