
import random
import math
import tensorflow as tf
import numpy as np
from typing import List, Tuple
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

def zeros(shape: Tuple[int,int]) -> List[List[float]]:
    # Tạo ma trận toàn số 0 với kích thước shape = (số dòng, số cột)
    return [[0.0 for _ in range(shape[1])] for _ in range(shape[0])]

def shape(mat):
    if isinstance(mat, np.ndarray):
        return mat.shape
    if not mat:
        return (0, 0)
    return (len(mat), len(mat[0]))


def mat_add(A, B):
    # Cộng 2 ma trận cùng kích thước
    m,n = shape(A)
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(m)]

def mat_sub(A, B):
    # Trừ 2 ma trận cùng kích thước
    m,n = shape(A)
    return [[A[i][j] - B[i][j] for j in range(n)] for i in range(m)]

def scalar_mul_mat(s, A):
    # Nhân ma trận với một số vô hướng s
    m,n = shape(A)
    return [[s * A[i][j] for j in range(n)] for i in range(m)]

def mat_transpose(A):
    # Chuyển vị ma trận (hàng thành cột)
    m,n = shape(A)
    return [[A[i][j] for i in range(m)] for j in range(n)]

def mat_dot(A, B):
    # Nhân ma trận A (m x k) với B (k x n)
    m, k = shape(A)
    kb, n = shape(B)
    assert k == kb, "Kích thước không phù hợp cho nhân ma trận"
    C = zeros((m,n))
    for i in range(m):
        Ai = A[i]        # lấy hàng i của A
        Ci = C[i]        # lấy hàng i của C (kết quả)
        for t in range(k):
            At = Ai[t]   # phần tử A[i][t]
            Bt = B[t]    # lấy hàng t của B
            for j in range(n):
                Ci[j] += At * Bt[j]   # cộng dồn tích
    return C

def mat_sum_rows(A):
    # Tính tổng theo từng cột (tức là sum các hàng), trả về 1 x n
    m,n = shape(A)
    s = [0.0]*n
    for i in range(m):
        for j in range(n):
            s[j] += A[i][j]
    return [s]

def mat_apply(A, f):
    # Áp dụng hàm f lên từng phần tử của ma trận
    m,n = shape(A)
    return [[f(A[i][j]) for j in range(n)] for i in range(m)]

# Các hàm kích hoạt cơ bản 
class Sigmoid:
    def __init__(self):
        self.out = None

    def forward (self, X):
        self.out = [[1.0/(1.0+math.exp(-x)) for x in row] for row in X]
        return self.out

    def backward(self, dA):
        m,n = len(dA), len(dA[0])
        dZ = [[0.0]*n for _ in range(m)]
        for i in range(m):
            for j in range(n):
                s = self.out[i][j]
                dZ[i][j] = dA[i][j] * s * (1 - s)
        return dZ

class Tanh:
    def __init__(self):
        self.out = None

    def forward (self, X):
        self.out = [[math.tanh(x) for x in row] for row in X]
        return self.out

    def backward(self, dA):
        m,n = len(dA), len(dA[0])
        dZ = [[0.0]*n for _ in range(m)]
        for i in range(m):
            for j in range(n):
                t = self.out[i][j]
                dZ[i][j] = dA[i][j]* (1-t*t)
        return dZ  

class LeakyReLU:
    def __init__(self, alpha = 0.01):
        self.alpha = alpha
        self.mask = None

    def forward (self, X):
        m,n = len(X), len(X[0])
        self.mask = [[X[i][j] > 0 for j in range(n)] for i in range(m)]
        return [[X[i][j] if self.mask[i][j] else self.alpha * X[i][j] for j in range(n)] for i in range(m)]
    

    def backward(self, dA):
        m,n = len(dA), len(dA[0])
        dZ = [[0.0]*n for _ in range(m)]
        for i in range(n):
            for j in range(n):
                dZ[i][j] = dA[i][j] * (1.0 if self.mask[i][j] else self.alpha)
        return dZ

class ReLU:
    def __init__(self):
        self.mask = None  # Lưu vị trí phần tử > 0

    def forward(self, X):
        m,n = shape(X)
        self.mask = [[X[i][j] > 0 for j in range(n)] for i in range(m)]
        return [[X[i][j] if self.mask[i][j] else 0.0 for j in range(n)] for i in range(m)]

    def backward(self, dA):
        m,n = shape(dA)
        dX = zeros((m,n))
        for i in range(m):
            for j in range(n):
                dX[i][j] = dA[i][j] if self.mask[i][j] else 0.0
        return dX


def softmax(X):
    m,n = len(X), len(X[0])
    out = [[0.0]*n for _ in range(m)]
    for i in range(m):
        row = X[i]
        maxval = max(row)
        exps = [math.exp(v - maxval) for v in row]
        s = sum(exps)
        out[i] = [e/s for e in exps]
    return out

class Dense:
    def __init__(self, in_dim: int, out_dim: int):
        self.in_dim = in_dim
        self.out_dim = out_dim
        # Khởi tạo trọng số ngẫu nhiên trong khoảng [-limit, limit]
        limit = math.sqrt(6 / (in_dim + out_dim))
        self.W = [[random.uniform(-limit, limit) for _ in range(out_dim)] for _ in range(in_dim)]
        self.b = [[0.0 for _ in range(out_dim)]]  # bias (1 x out_dim)
        self.X_cache = None  # Lưu input để dùng trong backward
        # Gradient
        self.dW = zeros((in_dim, out_dim))
        self.db = [[0.0 for _ in range(out_dim)]]

    def forward(self, X):
        # Tính Z = X·W + b
        Z = mat_dot(X, self.W)
        m, _ = shape(Z)
        for i in range(m):
            for j in range(self.out_dim):
                Z[i][j] += self.b[0][j]
        self.X_cache = X
        return Z

    def backward(self, dZ):
        # dZ: gradient từ tầng sau (m x out_dim)
        X = self.X_cache
        m, _ = shape(X)
        # dW = X^T · dZ / m
        Xt = mat_transpose(X)
        dW_full = mat_dot(Xt, dZ)
        self.dW = scalar_mul_mat(1.0/m, dW_full)
        # db = tổng hàng của dZ / m
        self.db = scalar_mul_mat(1.0/m, mat_sum_rows(dZ))
        # dA_prev = dZ · W^T
        Wt = mat_transpose(self.W)
        dA_prev = mat_dot(dZ, Wt)
        return dA_prev

    def step(self, lr: float):
        # Cập nhật tham số theo SGD
        for i in range(self.in_dim):
            for j in range(self.out_dim):
                self.W[i][j] -= lr * self.dW[i][j]
        for j in range(self.out_dim):
            self.b[0][j] -= lr * self.db[0][j]

def softmax_and_loss(logits, labels):
    # logits: m x C, labels: m phần tử (class index)
    m, C = shape(logits)
    probs = zeros((m,C))
    loss = 0.0
    for i in range(m):
        row = logits[i]
        # trừ max để tránh overflow
        maxlog = max(row)
        exps = [math.exp(x - maxlog) for x in row]
        s = sum(exps)
        p = [e / s for e in exps]
        probs[i] = p
        yi = labels[i]
        # cross entropy loss
        loss -= math.log(max(p[yi], 1e-15))
    loss /= m
    return probs, loss

def softmax_backward(probs, labels):
    # dZ = (probs - onehot(y)) / m
    m, C = shape(probs)
    dZ = [row[:] for row in probs]
    for i in range(m):
        dZ[i][labels[i]] -= 1.0
    invm = 1.0/m
    for i in range(m):
        for j in range(C):
            dZ[i][j] *= invm
    return dZ


def make_dataset(n_per_class=659, std=1.43):
    data, labels = [], []
    # lớp 0 quanh (-1.5, -1.5)
    for _ in range(n_per_class):
        x = random.gauss(-3.5, std)
        y = random.gauss(-3.5, std)
        data.append([x,y]); labels.append(0)
    # lớp 1 quanh (1.5, 1.5)
    for _ in range(n_per_class):
        x = random.gauss(3.5, std)
        y = random.gauss(3.5, std)
        data.append([x,y]); labels.append(1)
    # xáo trộn dữ liệu
    combined = list(zip(data, labels))
    random.shuffle(combined)
    data[:], labels[:] = zip(*combined)
    return list(data), list(labels)

def accuracy(probs, labels):
    m, C = shape(probs)
    correct = 0
    for i in range(m):
        pred = max(range(C), key=lambda j: probs[i][j])  # chọn class có xác suất cao nhất
        if pred == labels[i]:
            correct += 1
    return correct/m
# Câu 02

transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = torchvision.datasets.MNIST(root="./data", train=True, transform=transforms, download=True)
test_dataset = torchvision.datasets.MNIST(root="./data", train=True, transform=transforms, download=True)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

class SimpleMLP(nn.Module):
    def __init__(self, activation = "relu"):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "sigmoid":
            self.activation = nn.Sigmoid()
        elif activation == "tanh":
            self.activation = nn.Tanh()
        elif activation == "leakyrelu":
            self.activation = nn.LeakyReLU()
        else: raise ValueError("Không tồn tại hàm activation")

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)
        return x
    

def train4(activation_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleMLP(activation=activation_name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(3):
        model.train()
        total_loss = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"[{activation_name}] Epoch {epoch+1}, Loss = {total_loss/len(train_loader): .4f}")
    
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    acc = correct/total
    print(f"[{activation_name}] Accuracy = {acc*100:.2f}%")
    return acc






# HUẤN LUYỆN MÔ HÌNH câu 3
def train1(activation = "relu"):
    if activation == "relu":
        act1 = ReLU()
    elif activation == "sigmoid":
        act1 = Sigmoid()
    elif activation == "tanh":
        act1 = Tanh()
    elif activation == "leakyrelu":
        act1 = LeakyReLU()
    else: raise ValueError("Không tồn tại hàm activation")

    densen1 = Dense(2,8)
    densen2 = Dense(8,2)

    X,y = make_dataset(3000, 2.7)
    lr = 0.01
    epochs = 180
    batch_size = 32
    for eopch in range(1, epochs+1):
        total_loss = 0
        for i in range(0, len(X), batch_size):
            Xb = X[i:i+batch_size]
            yb = y[i:i+batch_size]

            # Lan truyền tiến
            Z1 = densen1.forward(Xb)
            A1 = act1.forward(Z1)
            Z2 = densen2.forward(A1)
            probs, loss = softmax_and_loss(Z2, yb)
            total_loss += loss*len(Xb)

            # Lan truyền ngược
            dZ2 = softmax_backward(probs,yb)
            dA1 = densen2.backward(dZ2)
            dZ1 = act1.backward(dA1)
            _ = densen1.backward(dZ1)

            # Cập nhật trọng số 
            densen1.step(lr)
            densen2.step(lr)

        print(f"Epoch {eopch: 02d} | Loss: {total_loss/len(X): .4f}")
    print("Training finished")


# Câu 04

def train5(activation="relu"):
    # Chọn hàm kích hoạt
    if activation == "relu":
        act1 = ReLU()
    elif activation == "sigmoid":
        act1 = Sigmoid()
    elif activation == "tanh":
        act1 = Tanh()
    elif activation == "leakyrelu":
        act1 = LeakyReLU()
    else: raise ValueError("Không tồn tại hàm activation")

    # Tạo các lớp Dense
    dense1 = Dense(2, 8)
    dense2 = Dense(8, 2)

    # Tạo dữ liệu
    X, y = make_dataset(4000, 1.7)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # Đảm bảo dữ liệu là NumPy array có đúng kích thước
    X_train = np.array(X_train, dtype=float).reshape(-1, 2)
    X_val = np.array(X_val, dtype=float).reshape(-1, 2)
    y_train = np.array(y_train, dtype=int).reshape(-1)
    y_val = np.array(y_val, dtype=int).reshape(-1)

    # Siêu tham số
    lr = 0.001
    epochs = 50
    batch_size = 32

    for epoch in range(1, epochs + 1):
        total_loss, correct, total = 0, 0, 0

        # Huấn luyện theo batch
        for i in range(0, len(X_train), batch_size):
            Xb = X_train[i:i + batch_size]
            yb = y_train[i:i + batch_size]

            # Lan truyền thuận
            Z1 = dense1.forward(Xb)
            A1 = act1.forward(Z1)
            Z2 = dense2.forward(A1)
            probs, loss = softmax_and_loss(Z2, yb)

            # Cập nhật thống kê
            total_loss += loss * len(Xb)
            correct += np.sum(np.argmax(probs, axis=1) == yb)
            total += len(yb)

            # Lan truyền ngược
            dZ2 = softmax_backward(probs, yb)
            dA1 = dense2.backward(dZ2)
            dZ1 = act1.backward(dA1)
            dense1.backward(dZ1)

            # Cập nhật trọng số
            dense1.step(lr)
            dense2.step(lr)

        # Tính toán chỉ số train
        train_loss = total_loss / len(X_train)
        train_acc = correct / total

        # Đánh giá trên tập validation
        Z1v = dense1.forward(X_val)
        A1v = act1.forward(Z1v)
        Z2v = dense2.forward(A1v)
        probsv, val_loss = softmax_and_loss(Z2v, y_val)
        val_acc = accuracy(probsv, y_val)

        print(f"Epoch {epoch:3d} | train loss {train_loss:.4f} | train acc {train_acc:.3f} | val loss {val_loss:.4f} | val acc {val_acc:.3f}")

    print(f"\nFinal train acc: {train_acc * 100:.2f}%")
    print(f"Final val acc: {val_acc * 100:.2f}%")
    return val_acc
class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X
    
    def backward(self , dLoss):
        for layer in reversed(self.layers):
            dLoss = layer.backward(dLoss)
        return dLoss
    
    def step(self, lr):
        for layer in self.layers:
            if hasattr(layer, "step"):
                layer.step(lr)

def load_iris_data():
    iris = load_iris()
    X = iris.data.tolist()
    y = iris.target.tolist()

    X = StandardScaler().fit_transform(X).tolist()
    return train_test_split(X, y, test_size=0.2, random_state=42)

def load_iris_data2(batch_size=16):
    iris = load_iris()
    X = iris.data
    y = iris.target

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size)
    return train_loader, val_loader

import matplotlib.pyplot as plt

def train2():
    X_train, X_val, y_train, y_val = load_iris_data()
    model = Sequential([
        Dense(4, 25),          
        ReLU(),
        Dense(25, 18),         
        ReLU(),                
        Dense(18, 10),         
        Tanh(),                
        Dense(10, 8),          
        LeakyReLU(0.1),        
        Dense(8, 3)            
    ])

    lr = 0.01
    epochs = 1000
    batch_size = 32

    # Danh sách lưu lịch sử
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(1, epochs + 1):
        total_loss, total_correct = 0, 0
        for i in range(0, len(X_train), batch_size):
            Xb = X_train[i:i + batch_size]
            yb = y_train[i:i + batch_size]
            Z = model.forward(Xb)
            probs, loss = softmax_and_loss(Z, yb)
            dZ = softmax_backward(probs, yb)
            model.backward(dZ)
            model.step(lr)

            total_loss += loss * len(Xb)
            total_correct += sum(1 for k in range(len(yb)) if probs[k].index(max(probs[k])) == yb[k])

        train_loss = total_loss / len(X_train)
        train_acc = total_correct / len(X_train)

        Z_val = model.forward(X_val)
        probs_val, val_loss = softmax_and_loss(Z_val, y_val)
        val_acc = accuracy(probs_val, y_val)

        # Lưu vào lịch sử
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch:3d} | train loss: {train_loss:.4f} | train acc {train_acc:.3f} | val acc {val_acc:.3f}")

    print("\nTraining finished")
    print(f"Final validation accuracy: {val_acc * 100:.2f}%")

    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Trục trái: Loss
    ax1.plot(train_losses, label='Train Loss', color='tab:blue', linewidth=2)
    ax1.plot(val_losses, label='Val Loss', color='tab:orange', linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')

    # Trục phải: Accuracy
    ax2 = ax1.twinx()
    ax2.plot(train_accs, label='Train Acc', color='tab:green', linestyle='--', linewidth=2)
    ax2.plot(val_accs, label='Val Acc', color='tab:red', linestyle='--', linewidth=2)
    ax2.set_ylabel("Accuracy", color='tab:red')
    ax2.tick_params(axis='y', labelcolor='tab:red')

    # Gộp legend của cả 2 trục
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='lower right')

    plt.title("Training Progress")
    plt.tight_layout()
    plt.show()

# Cài đặt với tensorflow
def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(10, activation = "relu", input_shape = (4,)),
        tf.keras.layers.Dense(3, activation = "softmax")
    ])
    model.compile(
        optimizer = tf.keras.optimizers.SGD(learning_rate = 0.05),
        loss = 'sparse_categorical_crossentropy',
        metrics = ['accuracy']                                   
    )
    return model

def train3():
    X_train, X_val, y_train, y_val = load_iris_data()
    
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_val = np.array(X_val)
    y_val = np.array(y_val)

    model = build_model()
    history = model.fit(
        X_train, y_train,
        validation_data = (X_val, y_val),
        epochs = 10,
        batch_size = 16,
        verbose = 2
    )
    print("\n Training completed")
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose = 0)
    print(f"Final validation accuracy: {val_acc*100:.2f}%")
    return model, history

class NeuralNet( nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        self.layer1 = nn.Linear(4,10)
        self.relu1 = nn.ReLU()
        self.layer2 = nn.Linear(10,8)
        self.sigmoid = nn.Sigmoid()
        self.layer3 = nn.Linear(8,3)
    
    def forward(self, x):
        x = self.layer1(x)
        x = self.relu1(x)
        x = self.layer2(x)
        x = self.sigmoid(x)
        x = self.layer3(x)
        return x

def train6(model, train_loader, val_loader, epochs=100, lr=0.005):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)

    # Danh sách lưu lại loss và acc theo từng epoch
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            outputs = model(Xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * Xb.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
        
        train_loss = total_loss / total
        train_acc = correct / total

        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for Xv, yv in val_loader:
                outputs = model(Xv)
                loss = criterion(outputs, yv)
                val_loss += loss.item() * Xv.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == yv).sum().item()
                val_total += yv.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch:3d} | train loss {train_loss:.4f} | train acc {train_acc:.3f} | val loss {val_loss:.4f} | val acc {val_acc:.3f}")

    print(f"Final validation accuracy: {val_acc * 100:.2f}%")
    plt.figure(figsize=(10,4))

    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs+1), train_losses, label='Train Loss')
    plt.plot(range(1, epochs+1), val_losses, label='Val Loss')
    plt.title('Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs+1), train_accs, label='Train Acc')
    plt.plot(range(1, epochs+1), val_accs, label='Val Acc')
    plt.title('Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    print("----------------------------------------------------------")
    activation = ["sigmoid", "relu", "leakyrelu", "tanh"] 
    for act in activation:
        print(act)
        train1(act)
    print("----------------------------------------------------------")
    train2()
    print("----------------------------------------------------------")
    train3()

    results_train4 = {}
    for act in activation:
        acc = train4(act)
        results_train4[act] = acc
    plt.bar(results_train4.keys(), results_train4.values(), color = "blue")
    plt.title("So sánh độ chính xác giữa các activation functions")
    plt.ylabel("Accuracy")
    plt.xlabel("Activation")
    plt.show()
    results_train5 = {}
    for act in activation:
        acc = train4(act)
        results_train5[act] = acc
    plt.bar(results_train5.keys(), results_train5.values(), color = "blue")
    plt.title("So sánh độ chính xác giữa các activation functions")
    plt.ylabel("Accuracy")
    plt.xlabel("Activation")
    plt.show()

    train_loader, val_loader = load_iris_data2()
    model = NeuralNet()
    train6(model, train_loader, val_loader, epochs=1000, lr=0.05)


