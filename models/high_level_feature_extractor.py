import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import  precision_score, recall_score, f1_score
from model import HigherLevelFeatureExtractor
from GAIT_DataSet import GAIT_DataSet
import random
import numpy as np
import matplotlib.pyplot as plt

# 设置随机数种子
seed = 50
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
print(f"Using device: {device}")

# 创建日志目录和文件
logs_dir = 'Logs'
os.makedirs(logs_dir, exist_ok=True)
timestamp = time.strftime("%Y%m%d-%H%M%S")
log_file = os.path.join(logs_dir, f'training_log_{timestamp}.txt')
image_file = os.path.join(logs_dir, f'training_curves_{timestamp}.png')

# 超参数配置
BATCH_SIZE = 32
NUM_EPOCHS = 10
LR = 0.0001
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


def load_dataset(normal_path, parkinson_path):
    """加载数据集并创建数据加载器"""
    dataset = GAIT_DataSet(normal_path, parkinson_path, transform=TRANSFORM)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_set, test_set = random_split(dataset, [train_size, test_size])

    # 打印数据集大小信息
    print(f"训练集: {len(train_set)} 样本")
    print(f"测试集: {len(test_set)} 样本")

    return (
        DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True),
        DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    )


def train(model, train_loader, test_loader, criterion, optimizer, epochs, log_path):
    """训练模型并记录指标"""
    train_losses = []
    train_accs = []
    test_losses = []
    test_accs = []

    # 记录数据集大小
    train_size = len(train_loader.dataset)
    test_size = len(test_loader.dataset)

    with open(log_path, 'a') as f:
        for epoch in range(epochs):
            # 训练阶段
            model.train()
            total_loss, correct, total_samples = 0.0, 0, 0
            for img, lbl in train_loader:
                img, lbl = img.to(device), lbl.to(device).float()
                batch_size = img.size(0)
                total_samples += batch_size

                optimizer.zero_grad()
                output = model(img).squeeze(1)
                loss = criterion(output, lbl)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * batch_size
                pred = (torch.sigmoid(output) > 0.5).float()
                correct += (pred == lbl).sum().item()

            # 计算训练指标
            train_loss = total_loss / total_samples
            train_acc = correct / total_samples
            train_losses.append(train_loss)
            train_accs.append(train_acc)

            # 测试阶段
            model.eval()
            test_total_loss, test_correct, test_samples = 0.0, 0, 0
            all_labels, all_preds = [], []
            with torch.no_grad():
                for img, lbl in test_loader:
                    img, lbl = img.to(device), lbl.to(device).float()
                    batch_size = img.size(0)
                    test_samples += batch_size

                    output = model(img).squeeze()
                    test_loss = criterion(output, lbl)
                    test_total_loss += test_loss.item() * batch_size

                    pred = (torch.sigmoid(output) > 0.5).float()
                    test_correct += (pred == lbl).sum().item()

                    # 收集最终评估数据
                    if epoch == epochs - 1:
                        all_labels.extend(lbl.cpu().tolist())
                        all_preds.extend(pred.cpu().tolist())

            # 计算测试指标
            test_loss = test_total_loss / test_samples
            test_acc = test_correct / test_samples
            test_losses.append(test_loss)
            test_accs.append(test_acc)

            # 打印每轮结果（包含样本数信息）
            log_info = f"Epoch {epoch + 1}/{epochs} | " \
                       f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} ({correct}/{total_samples}) | " \
                       f"Test Loss: {test_loss:.4f}, Acc: {test_acc:.4f} ({test_correct}/{test_samples})"
            print(log_info)
            f.write(log_info + "\n")

            # 每轮结束后重置样本计数器
            #total_samples, test_samples = 0, 0

    # 最后一轮计算P、R、F值
    if epochs > 0 and len(all_labels) > 0:
        final_precision = precision_score(all_labels, all_preds, zero_division=0)
        final_recall = recall_score(all_labels, all_preds, zero_division=0)
        final_f1 = f1_score(all_labels, all_preds, zero_division=0)

        # 打印最终指标
        print(f"\nFinal Metrics on Test Set:")
        print(f"Precision: {final_precision:.4f}, Recall: {final_recall:.4f}, F1: {final_f1:.4f}")
        print(f"Test Samples: {len(all_labels)}, Correct: {sum(1 for p, l in zip(all_preds, all_labels) if p == l)}")

        return {
            "train": {"loss": train_losses, "acc": train_accs},
            "test": {"loss": test_losses, "acc": test_accs},
            "final_metrics": {
                "precision": final_precision,
                "recall": final_recall,
                "f1": final_f1
            }
        }
    return None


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
    # normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_GEIs_back.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_GEIs_back.json'

    # normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_GEIs_front.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_GEIs_front.json'

    # normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_silhouettes_front.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_silhouettes_front.json'

    # normal_root_dir = r'D:\lxy\graduate_title\Jsons\N_IT_silhouettes_back.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsons\P_IT_silhouettes_back.json'





    # normal_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\N_IST_GEIs_front.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\P_IST_GEIs_front.json'

    normal_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\N_IST_GEIs_back.json'
    parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\P_IST_GEIs_back.json'

    # normal_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\N_IT_GEIs_back.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\P_IT_GEIs_back.json'

    # normal_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\N_IT_GEIs_front.json'
    # parkinsonian_root_dir = r'D:\lxy\graduate_title\Jsonsguanfang\P_IT_GEIs_front.json'








    # 记录实验配置
    with open(log_file, 'w') as f:
        f.write(f"Normal JSON: {os.path.basename(normal_root_dir)}\n")
        f.write(f"Parkinsonian JSON: {os.path.basename(parkinsonian_root_dir)}\n")
        f.write(f"Batch Size: {BATCH_SIZE}, Epochs: {NUM_EPOCHS}, LR: {LR}\n\n")

    # 初始化特征提取器和分类器
    feature_extractor = HigherLevelFeatureExtractor().to(device)
    classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, 1)
    ).to(device)

    # 组合模型
    model = nn.Sequential(feature_extractor, classifier).to(device)

    criterion = nn.BCEWithLogitsLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    train_loader, test_loader = load_dataset(normal_root_dir, parkinsonian_root_dir)

    # 执行训练
    print("\nStarting training...")
    results = train(model, train_loader, test_loader, criterion, optimizer, NUM_EPOCHS, log_file)

    # 输出最终评估结果
    if results:
        print("\nFinal Evaluation:")
        print(f"Test Accuracy: {results['test']['acc'][-1]:.4f}")
        print(f"Precision: {results['final_metrics']['precision']:.4f}, "
              f"Recall: {results['final_metrics']['recall']:.4f}, "
              f"F1: {results['final_metrics']['f1']:.4f}")

        # 绘制并保存训练曲线
        plot_training_curves(results['train']['loss'], results['test']['acc'], NUM_EPOCHS, image_file)