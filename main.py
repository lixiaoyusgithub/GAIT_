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
import matplotlib.pyplot as plt
from model import FeatureFusion
from GAIT_DataSet import GAIT_DataSet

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

    plt.tight_layout()

    # 先保存图形
    plt.savefig(save_path)
    #plt.savefig(save_path, format='eps', dpi=300)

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

    #normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IST_silhouettes_back.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IST_silhouettes_back.json'

    # GAIT-IT数据集实验
    #normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_GEIs_back.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_GEIs_back.json'

    #normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_GEIs_front.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_GEIs_front.json'

    #normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_silhouettes_front.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_silhouettes_front.json'

    #normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_silhouettes_back.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_silhouettes_back.json'








    #normal_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\N_IST_GEIs_front.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\P_IST_GEIs_front.json'

    #normal_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\N_IST_GEIs_back.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\P_IST_GEIs_back.json'

    #normal_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\N_IT_GEIs_back.json'
    #parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\P_IT_GEIs_back.json'

    normal_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\N_IT_GEIs_front.json'
    parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\P_IT_GEIs_front.json'

    # 记录实验配置
    with open(log_file, 'w') as f:
        f.write(f"Normal JSON: {os.path.basename(normal_root_dir)}\n")
        f.write(f"Parkinsonian JSON: {os.path.basename(parkinsonian_root_dir)}\n\n")

    # 数据加载
    train_loader, test_loader = setup_data_loaders(normal_root_dir, parkinsonian_root_dir)

    # 模型、损失函数和优化器
    model = FeatureFusion(fusion_type='cat').to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    num_epochs = 10

    # 训练和评估
    train_losses, train_accs, test_losses, test_accs = train_and_evaluate(
        model, train_loader, test_loader, criterion, optimizer, num_epochs, log_file
    )

    # 绘制并保存训练曲线
    plot_training_curves(train_losses, test_accs, num_epochs, image_file)

    # 最终评估
    print("\nFinal Evaluation:")
    final_loss, final_acc, precision, recall, f1 = evaluate_model(model, test_loader, criterion)
    print(f"\nAccuracy: {final_acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")