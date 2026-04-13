from torchvision.models import  resnet18, ResNet18_Weights
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import precision_score, recall_score, f1_score
from GAIT_DataSet import GAIT_DataSet

# 低级特征提取器模型类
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
    def __init__(self, weight=0.5):
        super().__init__()
        # 低级特征提取器
        self.low_level_extractor = ResNet18LowLevelFeatureExtractor(output_dim=128)
        # 高级特征提取器
        self.high_level_extractor = HigherLevelFeatureExtractor(output_dim=512)

        # 调整维度使其匹配
        self.low_level_fc = nn.Linear(128, 512)
        self.high_level_fc = nn.Linear(512, 512)

        # 融合后的全连接层
        self.fc1 = nn.Linear(512, 256)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(128, 2)

        # 加权权重
        self.weight = weight

    def forward(self, x):
        # 提取并调整低级特征维度
        low_level_feature = self.low_level_extractor(x)
        low_level_feature = self.low_level_fc(low_level_feature)

        # 提取并调整高级特征维度
        high_level_feature = self.high_level_extractor(x)
        high_level_feature = self.high_level_fc(high_level_feature)

        # 加权融合
        fused_feature = self.weight * low_level_feature + (1 - self.weight) * high_level_feature

        # 通过全连接层
        x = self.relu1(self.fc1(fused_feature))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x


# 设置随机数种子
seed = 50
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# 配置设备和日志
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
print(f"Device: {device}")

# 创建日志目录和文件
logs_dir = 'Logs_test'
os.makedirs(logs_dir, exist_ok=True)
timestamp = time.strftime("%Y%m%d-%H%M%S")
log_file = os.path.join(logs_dir, f'training_log_{timestamp}.txt')
image_file = os.path.join(logs_dir, f'training_curves_{timestamp}.png')

# 数据预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

def setup_data_loaders(normal_root, parkinsonian_root, batch_size=32, train_ratio=0.8):
    """创建训练集和测试集的数据加载器"""
    dataset = GAIT_DataSet(normal_root, parkinsonian_root, transform=transform)
    train_size = int(train_ratio * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    )

def train_and_evaluate(model, train_loader, test_loader, criterion, optimizer, num_epochs, log_path):
    """训练并评估模型，返回训练和测试指标"""
    train_losses, train_accs = [], []
    test_losses, test_accs = [], []

    with open(log_path, 'a') as f:

        for epoch in range(num_epochs):
            # 训练阶段
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            train_loss = running_loss / len(train_loader)
            train_acc = correct / total
            train_losses.append(train_loss)
            train_accs.append(train_acc)

            # 测试阶段
            if epoch == num_epochs - 1:  # 仅在最后一轮计算P、R、F
                test_loss, test_acc, precision, recall, f1 = evaluate_model(model, test_loader, criterion)
                log_info = (
                    f"Epoch [{epoch + 1}/{num_epochs}] | "
                    f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                    f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f} | "
                    f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}"
                )
            else:  # 其他轮次只计算损失和准确率
                test_loss, test_acc = evaluate_model(model, test_loader, criterion, calculate_detailed=False)
                log_info = (
                    f"Epoch [{epoch + 1}/{num_epochs}] | "
                    f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                    f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}"
                )

            test_losses.append(test_loss)
            test_accs.append(test_acc)

            print(log_info)
            f.write(log_info + "\n")

    return train_losses, train_accs, test_losses, test_accs

def evaluate_model(model, data_loader, criterion, calculate_detailed=True):
    """评估模型并返回损失、准确率，可选择计算精确率、召回率和F1分数"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_predicted = []

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            if calculate_detailed:  # 仅在需要时收集所有标签和预测结果
                all_labels.extend(labels.cpu().tolist())
                all_predicted.extend(predicted.cpu().tolist())

    avg_loss = running_loss / len(data_loader)
    accuracy = correct / total

    if calculate_detailed:
        precision = precision_score(all_labels, all_predicted, average='binary')
        recall = recall_score(all_labels, all_predicted, average='binary')
        f1 = f1_score(all_labels, all_predicted, average='binary')
        return avg_loss, accuracy, precision, recall, f1

    return avg_loss, accuracy

import matplotlib.pyplot as plt

def plot_training_curves(train_losses, test_accs, num_epochs, save_path):
    """绘制训练过程曲线并保存为图片格式"""
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(range(1, num_epochs + 1), train_losses, 'o-', label='Train Loss', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')

    plt.subplot(1, 2, 2)
    plt.plot(range(1, num_epochs + 1), test_accs, 's-', label='Test Accuracy', color='blue')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')

    plt.tight_layout()

    # 先保存图形
    plt.savefig(save_path)

    # 再显示图形
    plt.show()

    plt.close()

if __name__ == "__main__":
    # 数据集配置
    # GAIT-IST数据集实验
    #normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IST_GEIs_front.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IST_GEIs_front.json'

    #normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IST_GEIs_back.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IST_GEIs_back.json'

    #normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IST_silhouettes_front.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IST_silhouettes_front.json'

    # normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IST_silhouettes_back.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IST_silhouettes_back.json'

    # GAIT-IT数据集实验
    #normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_GEIs_back.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_GEIs_back.json'

    # normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_GEIs_front.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_GEIs_front.json'

    # normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_silhouettes_front.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_silhouettes_front.json'

    # normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_silhouettes_back.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_silhouettes_back.json'



    #normal_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\N_IST_GEIs_front.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\P_IST_GEIs_front.json'

    normal_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\N_IST_GEIs_back.json'
    parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\P_IST_GEIs_back.json'

    #normal_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\N_IT_GEIs_back.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\P_IT_GEIs_back.json'

    #normal_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\N_IT_GEIs_front.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\P_IT_GEIs_front.json'


    # 记录实验配置
    with open(log_file, 'w') as f:
        f.write(f"Normal JSON: {os.path.basename(normal_root_dir)}\n")
        f.write(f"Parkinsonian JSON: {os.path.basename(parkinsonian_root_dir)}\n\n")

    # 数据加载
    train_loader, test_loader = setup_data_loaders(normal_root_dir, parkinsonian_root_dir)

    # 超参数
    num_epochs = 10
    criterion = nn.CrossEntropyLoss().to(device)

    # 不同的加权权重
    weights = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    for weight in weights:
        print(f"Running experiment with weight: {weight}")
        # 模型和优化器
        model = FeatureFusion(weight=weight).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.0001)

        # 记录当前权重的日志
        current_log_file = log_file.replace('.txt', f'_weight_{weight}.txt')
        with open(current_log_file, 'w') as f:
            f.write(f"Experiment with weight: {weight}\n")

        # 训练和评估
        train_losses, train_accs, test_losses, test_accs = train_and_evaluate(
            model, train_loader, test_loader, criterion, optimizer, num_epochs, current_log_file
        )

        # 绘制并保存训练曲线
        current_image_file = image_file.replace('.eps', f'_weight_{weight}.png')  # 将文件扩展名修改为 .png
        plot_training_curves(train_losses, test_accs, num_epochs, current_image_file)

        # 最终评估
        print("\nFinal Evaluation:")
        final_loss, final_acc, precision, recall, f1 = evaluate_model(model, test_loader, criterion)
        print(f"Weight: {weight}, Accuracy: {final_acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        with open(current_log_file, 'a') as f:
            f.write(f"\nFinal Evaluation:\n")
            f.write(f"Weight: {weight}, Accuracy: {final_acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}\n")