import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import matplotlib.pyplot as plt
from model import FeatureFusion
from GAIT_DataSet import GAIT_DataSet

# 设置随机数种子
seed = 42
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
logs_dir = 'Logs'
os.makedirs(logs_dir, exist_ok=True)
timestamp = time.strftime("%Y%m%d-%H%M%S")
log_file = os.path.join(logs_dir, f'training_log_{timestamp}.txt')
image_file = os.path.join(logs_dir, f'training_curves_{timestamp}.eps')

# 数据预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# 超参数配置
BATCH_SIZE = 32
NUM_EPOCHS = 10
LR = 0.0001
WEIGHT_DECAY = 1e-5


def setup_data_loaders(normal_root, parkinsonian_root, batch_size=32, train_ratio=0.8):
    """创建训练集和测试集的数据加载器"""
    dataset = GAIT_DataSet(normal_root, parkinsonian_root, transform=transform)
    train_size = int(train_ratio * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

    # 打印数据集大小信息
    print(f"训练集: {len(train_dataset)} 样本")
    print(f"测试集: {len(test_dataset)} 样本")

    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    )


def train_and_evaluate(model, train_loader, test_loader, criterion, optimizer, num_epochs, log_path):
    """训练并评估模型，返回训练和测试指标"""
    train_losses, train_accs = [], []
    test_losses, test_accs = [], []

    # 记录最终评估指标
    final_metrics = {}

    with open(log_path, 'a') as f:
        for epoch in range(num_epochs):
            # 训练阶段
            model.train()
            total_loss, correct, total_samples = 0.0, 0, 0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                batch_size = images.size(0)
                total_samples += batch_size

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * batch_size
                _, predicted = outputs.max(1)
                correct += predicted.eq(labels).sum().item()

            # 计算训练指标
            train_loss = total_loss / total_samples
            train_acc = correct / total_samples
            train_losses.append(train_loss)
            train_accs.append(train_acc)

            # 测试阶段
            test_loss, test_acc, precision, recall, f1 = evaluate_model(
                model, test_loader, criterion,
                calculate_detailed=(epoch == num_epochs - 1)
            )  # 修复括号不匹配

            test_losses.append(test_loss)
            test_accs.append(test_acc)

            # 构建日志信息
            log_info = f"Epoch {epoch + 1}/{num_epochs} | " \
                       f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | " \
                       f"Test Loss: {test_loss:.4f}, Acc: {test_acc:.4f}"

            # 如果是最后一轮，添加详细指标
            if epoch == num_epochs - 1:
                log_info += f" | Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}"
                final_metrics = {
                    "precision": precision,
                    "recall": recall,
                    "f1": f1
                }

            print(log_info)
            f.write(log_info + "\n")

    return {
        "train": {"loss": train_losses, "acc": train_accs},
        "test": {"loss": test_losses, "acc": test_accs},
        "final_metrics": final_metrics
    }

def evaluate_model(model, data_loader, criterion, calculate_detailed=True):
    """评估模型并返回损失、准确率，可选择计算精确率、召回率和F1分数"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total_samples = 0
    all_labels = []
    all_predicted = []

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            batch_size = images.size(0)
            total_samples += batch_size

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * batch_size
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()

            if calculate_detailed:  # 仅在需要时收集所有标签和预测结果
                all_labels.extend(labels.cpu().tolist())
                all_predicted.extend(predicted.cpu().tolist())

    # 计算平均损失和准确率
    avg_loss = total_loss / total_samples
    accuracy = correct / total_samples

    # 计算详细指标
    precision, recall, f1 = 0.0, 0.0, 0.0
    if calculate_detailed and total_samples > 0:
        precision = precision_score(all_labels, all_predicted, average='binary', zero_division=0)
        recall = recall_score(all_labels, all_predicted, average='binary', zero_division=0)
        f1 = f1_score(all_labels, all_predicted, average='binary', zero_division=0)

    return avg_loss, accuracy, precision, recall, f1


def plot_training_curves(train_losses, test_accs, num_epochs, save_path):
    """绘制训练过程曲线并保存为EPS格式"""
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(range(1, num_epochs + 1), train_losses, 'o-', label='Train Loss', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')


    plt.subplot(1, 2, 2)
    plt.plot(range(1, num_epochs + 1), test_accs, 's-', label='Test Accuracy', color='blue')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)  # 确保测试准确率范围在0到1之间

    plt.tight_layout()

    # 先保存图形
    plt.savefig(save_path, format='eps', dpi=300)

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

    # normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IST_silhouettes_front.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IST_silhouettes_front.json'

    # normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IST_silhouettes_back.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IST_silhouettes_back.json'

    # GAIT-IT数据集实验
    #normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_GEIs_back.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_GEIs_back.json'

    normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_GEIs_front.json'
    parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_GEIs_front.json'

    # normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_silhouettes_front.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_silhouettes_front.json'

    # normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_silhouettes_back.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_silhouettes_back.json'

    # 记录实验配置
    with open(log_file, 'w') as f:
        f.write(f"Normal JSON: {os.path.basename(normal_root_dir)}\n")
        f.write(f"Parkinsonian JSON: {os.path.basename(parkinsonian_root_dir)}\n")
        f.write(f"Batch Size: {BATCH_SIZE}, Epochs: {NUM_EPOCHS}, LR: {LR}, Weight Decay: {WEIGHT_DECAY}\n\n")

    # 数据加载
    train_loader, test_loader = setup_data_loaders(normal_root_dir, parkinsonian_root_dir, BATCH_SIZE)

    # 模型、损失函数和优化器
    model = FeatureFusion().to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # 打印模型信息
    print(f"Model: {model.__class__.__name__}")
    print(f"Optimizer: Adam, LR: {LR}, Weight Decay: {WEIGHT_DECAY}")
    print(f"Criterion: CrossEntropyLoss")

    # 训练和评估
    print("\nStarting training...")
    results = train_and_evaluate(
        model, train_loader, test_loader, criterion, optimizer, NUM_EPOCHS, log_file
    )

    # 输出最终评估结果
    if results:
        print("\nFinal Evaluation:")
        print(f"Test Accuracy: {results['test']['acc'][-1]:.4f}")
        print(f"Precision: {results['final_metrics']['precision']:.4f}, "
              f"Recall: {results['final_metrics']['recall']:.4f}, "
              f"F1: {results['final_metrics']['f1']:.4f}")

        # 绘制并保存训练曲线
        plot_training_curves(
            results['train']['loss'],
            results['test']['acc'],
            NUM_EPOCHS,
            image_file
        )