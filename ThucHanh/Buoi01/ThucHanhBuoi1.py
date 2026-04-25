# Họ và tên: Huỳnh Thanh Phong
# MSSV: b2207555
# Học phần: Deep Learning HKI 25-26
# -----------------------------------------

import random
import math
from typing import List, Tuple

# ĐOẠN CODE BÀI 01
# -------------------------
# Các hàm toán ma trận cơ bản (dạng list of lists)
# -------------------------
def zeros(shape: Tuple[int,int]) -> List[List[float]]:
    # Tạo ma trận toàn số 0 với kích thước shape = (số dòng, số cột)
    return [[0.0 for _ in range(shape[1])] for _ in range(shape[0])]

def shape(mat: List[List[float]]) -> Tuple[int,int]:
    # Lấy kích thước (số dòng, số cột) của ma trận
    return (len(mat), len(mat[0]) if mat else 0)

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

# -------------------------
# Lớp Dense (fully connected layer)
# -------------------------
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

# -------------------------
# Hàm kích hoạt ReLU
# -------------------------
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

# -------------------------
# Softmax + Cross-Entropy loss (gộp lại để ổn định số)
# -------------------------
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

# -------------------------
# Hàm tạo dữ liệu: 2 cụm Gaussian
# -------------------------
def make_two_gaussians(n_per_class=659, std=1.43):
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
    return data, list(labels)

# -------------------------
# Độ chính xác (accuracy)
# -------------------------
def accuracy_from_probs(probs, labels):
    m, C = shape(probs)
    correct = 0
    for i in range(m):
        pred = max(range(C), key=lambda j: probs[i][j])  # chọn class có xác suất cao nhất
        if pred == labels[i]:
            correct += 1
    return correct/m

# -------------------------
# Vòng lặp huấn luyện
# -------------------------
def train1():
    random.seed(42)
    # sinh dữ liệu
    X, y = make_two_gaussians(1500, std=7.6)
    # chia train/test
    split = int(0.8*len(X))
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    # định nghĩa mô hình
    dense1 = Dense(2, 8)
    act1 = ReLU()
    dense2 = Dense(8, 2)

    epochs = 380
    batch_size = 32
    lr = 0.0001

    for epoch in range(1, epochs+1):
        # SGD mini-batch: shuffle dữ liệu mỗi epoch
        combined = list(zip(X_train, y_train))
        random.shuffle(combined)
        X_train[:], y_train[:] = zip(*combined)

        total_loss = 0.0
        # duyệt theo từng batch
        for i in range(0, len(X_train), batch_size):
            Xb = X_train[i:i+batch_size]
            yb = y_train[i:i+batch_size]

            # forward
            Z1 = dense1.forward(Xb)     # (m x 8)
            A1 = act1.forward(Z1)       # (m x 8)
            Z2 = dense2.forward(A1)     # (m x 2)
            probs, loss = softmax_and_loss(Z2, yb)
            total_loss += loss * len(Xb)

            # backward
            dZ2 = softmax_backward(probs, yb)  # grad ở output
            dA1 = dense2.backward(dZ2)         # grad qua Dense2
            dZ1 = act1.backward(dA1)           # grad qua ReLU
            _ = dense1.backward(dZ1)           # grad qua Dense1

            # cập nhật tham số
            dense2.step(lr)
            dense1.step(lr)

        avg_loss = total_loss/len(X_train)

        # đánh giá train/test
        Z1t = dense1.forward(X_train); A1t = act1.forward(Z1t); Z2t = dense2.forward(A1t)
        probstrain, losstrain = softmax_and_loss(Z2t, y_train)
        acc_train = accuracy_from_probs(probstrain, y_train)

        Z1v = dense1.forward(X_test); A1v = act1.forward(Z1v); Z2v = dense2.forward(A1v)
        probsval, lossval = softmax_and_loss(Z2v, y_test)
        acc_val = accuracy_from_probs(probsval, y_test)

        # in kết quả mỗi vài epoch
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch {epoch:3d} | train loss {losstrain:.4f}, train acc {acc_train:.3f} | val loss {lossval:.4f}, val acc {acc_val:.3f}")

    print("Training finished.")
    print(f"Final test accuracy: {acc_val:.3f}")


#ĐOẠN CODE THỨ 2
class Sigmoid:
    def __init__(self):
        self.A_cache = None
    def forward(self, X):
        A = mat_apply(X, lambda z: 1.0/(1.0 + math.exp(-z)))
        self.A_cache = A
        return A
    def backward(self, dA):
        m,n = shape(dA)
        dZ = zeros((m,n))
        for i in range(m):
            for j in range(n):
                a = self.A_cache[i][j]
                dZ[i][j] = dA[i][j] * a * (1-a)
        return dZ
    
#Traning loop
def train2():
    random.seed(42)
    # sinh dữ liệu
    X, y = make_two_gaussians(1500, std=7.6)
    # chia train/test
    split = int(0.8*len(X))
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    # định nghĩa mô hình
    dense1 = Dense(2, 8)
    act1 = Sigmoid()
    dense2 = Dense(8, 2)

    epochs = 380
    batch_size = 32
    lr = 0.0001

    for epoch in range(1, epochs+1):
        # SGD mini-batch: shuffle dữ liệu mỗi epoch
        combined = list(zip(X_train, y_train))
        random.shuffle(combined)
        X_train[:], y_train[:] = zip(*combined)

        total_loss = 0.0
        # duyệt theo từng batch
        for i in range(0, len(X_train), batch_size):
            Xb = X_train[i:i+batch_size]
            yb = y_train[i:i+batch_size]

            # forward
            Z1 = dense1.forward(Xb)     # (m x 8)
            A1 = act1.forward(Z1)       # (m x 8)
            Z2 = dense2.forward(A1)     # (m x 2)
            probs, loss = softmax_and_loss(Z2, yb)
            total_loss += loss * len(Xb)

            # backward
            dZ2 = softmax_backward(probs, yb)  # grad ở output
            dA1 = dense2.backward(dZ2)         # grad qua Dense2
            dZ1 = act1.backward(dA1)           # grad qua ReLU
            _ = dense1.backward(dZ1)           # grad qua Dense1

            # cập nhật tham số
            dense2.step(lr)
            dense1.step(lr)

        avg_loss = total_loss/len(X_train)

        # đánh giá train/test
        Z1t = dense1.forward(X_train); A1t = act1.forward(Z1t); Z2t = dense2.forward(A1t)
        probstrain, losstrain = softmax_and_loss(Z2t, y_train)
        acc_train = accuracy_from_probs(probstrain, y_train)

        Z1v = dense1.forward(X_test); A1v = act1.forward(Z1v); Z2v = dense2.forward(A1v)
        probsval, lossval = softmax_and_loss(Z2v, y_test)
        acc_val = accuracy_from_probs(probsval, y_test)

        # in kết quả mỗi vài epoch
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch {epoch:3d} | train loss {losstrain:.4f}, train acc {acc_train:.3f} | val loss {lossval:.4f}, val acc {acc_val:.3f}")

    print("Training finished.")
    print(f"Final test accuracy: {acc_val:.3f}")



#ĐOẠN CODE 3
class Dropout:
    def __init__(self, p=0.5):
        self.p = p
        self.mask = None
        self.training = True
    def forward(self, X):
        if not self.training:
            return X
        m,n = shape(X)
        self.mask = [[(random.random()< self.p) for _ in range(n)] for _ in range(m)] 
        return [[X[i][j] * self.mask[i][j] / self.p for j in range(n)] for i in range(m)]
    
    def backward(self, dA):
        if not self.training:
            return dA
        m,n = shape(dA)
        return [[dA[i][j] * self.mask[i][j] / self.p for j in range(n)] for i in range(m)]

class Dense:
    def __init__(self, in_dim: int, out_dim: int, l2_lambda = 0.0):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.l2_lambda = l2_lambda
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
                grad = self.dW[i][j] + self.l2_lambda * self.W[i][j]
                self.W[i][j] -= lr * grad
        for j in range(self.out_dim):
            self.b[0][j] -= lr * self.db[0][j]
def train3():
    random.seed(42)
    # sinh dữ liệu
    X, y = make_two_gaussians(1500, std=7.6)
    # chia train/test
    split = int(0.8*len(X))
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    # định nghĩa mô hình
    dense1 = Dense(in_dim = 2,out_dim = 8, l2_lambda = 1e-3)
    act1 = ReLU()
    drop1 = Dropout(p=0.8)
    dense2 = Dense(in_dim=8,out_dim= 2, l2_lambda=1e-3)


    epochs =380
    batch_size = 32
    lr = 0.0001

    for epoch in range(1, epochs+1):
        # SGD mini-batch: shuffle dữ liệu mỗi epoch
        combined = list(zip(X_train, y_train))
        random.shuffle(combined)
        X_train[:], y_train[:] = zip(*combined)

        total_loss = 0.0
        # duyệt theo từng batch
        for i in range(0, len(X_train), batch_size):
            Xb = X_train[i:i+batch_size]
            yb = y_train[i:i+batch_size]

            # forward
            Z1 = dense1.forward(Xb)     # (m x 8)
            A1 = act1.forward(Z1)       # (m x 8)
            Z2 = dense2.forward(A1)     # (m x 2)
            probs, loss = softmax_and_loss(Z2, yb)
            total_loss += loss * len(Xb)

            # backward
            dZ2 = softmax_backward(probs, yb)  # grad ở output
            dA1 = dense2.backward(dZ2)         # grad qua Dense2
            dZ1 = act1.backward(dA1)           # grad qua ReLU
            _ = dense1.backward(dZ1)           # grad qua Dense1

            # cập nhật tham số
            dense2.step(lr)
            dense1.step(lr)

        avg_loss = total_loss/len(X_train)

        # đánh giá train/test
        Z1t = dense1.forward(X_train); A1t = act1.forward(Z1t); Z2t = dense2.forward(A1t)
        probstrain, losstrain = softmax_and_loss(Z2t, y_train)
        acc_train = accuracy_from_probs(probstrain, y_train)

        Z1v = dense1.forward(X_test); A1v = act1.forward(Z1v); Z2v = dense2.forward(A1v)
        probsval, lossval = softmax_and_loss(Z2v, y_test)
        acc_val = accuracy_from_probs(probsval, y_test)

        # in kết quả mỗi vài epoch
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch {epoch:3d} | train loss {losstrain:.4f}, train acc {acc_train:.3f} | val loss {lossval:.4f}, val acc {acc_val:.3f}")

    print("Training finished.")
    print(f"Final test accuracy: {acc_val:.3f}")


#ĐOẠN CODE 4   
import random 
import numpy as np 
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
#Cấu hình 
SEED = 42
BATCH_SIZE = 32
EPOCHS = 380
LR = 0.0001
L2_LAMBDA = 1e-3
DROPOUT_P = 0.2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#Cố định seed cho reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

#Model: MLP với Droput
class SimpleMLP(nn.Module):
    def __init__(self, input_dim = 2, hidden_dim = 8, output_dim = 2, dropout_p= 0.2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc2 = nn.Linear(hidden_dim,output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def accuracy_from_logits(logits, labels):
    preds = logits.argmax(dim = 1)
    return (preds == labels).float().mean().item()

def train4():
    random.seed(42)

    # sinh dữ liệu
    X, y = make_two_gaussians(1500, std=7.6)
    # ép kiểu sang numpy array
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    X = X.astype(np.float32)
    y = np.array(y, dtype=np.int64)

    # chia train/test
    split = int(0.8 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    # tạo dataset và dataloader
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # mô hình
    model = SimpleMLP(input_dim=2, hidden_dim=8, output_dim=2, dropout_p=DROPOUT_P).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LR, weight_decay=L2_LAMBDA)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        n_examples = 0

        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            logits = model(xb)
            loss = criterion(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            b = xb.shape[0]
            running_loss += loss.item() * b
            running_acc += accuracy_from_logits(logits, yb) * b
            n_examples += b

        train_loss = running_loss / n_examples
        train_acc = running_acc / n_examples

        # đánh giá
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        n_val = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                logits = model(xb)
                loss = criterion(logits, yb)
                b = xb.shape[0]
                val_loss += loss.item() * b
                val_acc += accuracy_from_logits(logits, yb) * b
                n_val += b

        val_loss /= n_val
        val_acc /= n_val

        if epoch % 5 == 0 or epoch == 1 or epoch == EPOCHS:
            print(f"Epoch {epoch:3d} - train loss {train_loss:.4f} - train acc {train_acc:.3f} - val loss {val_loss:.4f} - val acc {val_acc:.3f}")

    print("Training finished")
    print(f"Final validation accuracy: {val_acc:.3f}")


#ĐOẠN CODE 05
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras  import layers

def train5():
    # sinh dữ liệu
    X, y = make_two_gaussians(1500, std=7.6)
    # ép kiểu sang numpy array
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    X = X.astype(np.float32)
    y = np.array(y, dtype=np.int64)
    split = int(0.8 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]
    model = keras.Sequential([
        layers.Dense(8, activation = "relu", input_shape = (2,),
                     kernel_regularizer = keras.regularizers.l2(1e-3)),
        layers.Dropout(0.2),
        layers.Dense(2, activation="softmax")
    ])
    model.compile(optimizer = keras.optimizers.SGD(learning_rate=0.0001),
                 loss = "sparse_categorical_crossentropy",
                 metrics = ["accuracy"])
    model.fit(X_train, y_train,
              validation_data = (X_test, y_test),
              epochs = 380,
              batch_size = 32,
              verbose = 2
              )
    loss, acc = model.evaluate(X_test, y_test, verbose = 0)
    print(f"Final validation accuracy: {acc: .3f}")


if __name__ == "__main__":
    print("Huấn luyện model 01\n")
    train1()
    print("Huấn luyện model 02\n")
    train2()
    print("Huấn luyện model 03\n")
    train3()
    print("Huấn luyện model 04\n")
    train4()
    print("Huấn luyện model 05\n")
    train5()
#Kết quả
# Model 01:
# Training finished.
# Final test accuracy: 0.540
# Model 02:
# Training finished.
# Final test accuracy: 0.278
# Model 03:
# Training finished.
# Final test accuracy: 0.540
# Model 04:
# Training finished
# Final validation accuracy: 0.717
# Model 05:
# Final validation accuracy:  0.732

