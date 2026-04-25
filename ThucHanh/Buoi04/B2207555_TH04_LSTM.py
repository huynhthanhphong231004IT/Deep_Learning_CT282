# ==== Phiên bản Keras ====
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

data = yf.download('AAPL', start='2018-01-01', end='2025-11-01')

close_prices = data[['Close']].values
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)

def create_dataset(dataset, time_step=60):
    X, Y = [], []
    for i in range(len(dataset) - time_step - 1):
        X.append(dataset[i:(i + time_step), 0])
        Y.append(dataset[i + time_step, 0])
    return np.array(X), np.array(Y)

time_step = 60
X, y = create_dataset(scaled_data, time_step)

train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(time_step, 1)),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    Dense(25),
    Dense(1)
])

model.compile(optimizer='adam', loss='mean_squared_error')
model.summary()

history = model.fit(X_train, y_train, epochs=30, batch_size=32, verbose=1)

predictions = model.predict(X_test)
predictions = scaler.inverse_transform(predictions)
y_true = scaler.inverse_transform(y_test.reshape(-1, 1))

plt.figure(figsize=(10, 6))
plt.plot(y_true, label='Giá thực tế')
plt.plot(predictions, label='Giá dự đoán')
plt.title('Dự đoán giá cổ phiếu bằng LSTM')
plt.xlabel('Thời gian')
plt.ylabel('Giá (USD)')
plt.legend()
plt.show()

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
mae = mean_absolute_error(y_true, predictions)
rmse = np.sqrt(mean_squared_error(y_true, predictions))
r2 = r2_score(y_true, predictions)
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2: {r2:.4f}")

errors = y_true - predictions
plt.figure(figsize=(10, 5))
plt.hist(errors, bins=50)
plt.title("Phân phối sai số dự đoán")
plt.xlabel("Sai số")
plt.ylabel("Tần suất")
plt.show()


# ==== Phiên bản LSTM tự cài đặt (NumPy) ====
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf
import matplotlib.pyplot as plt

data = yf.download('AAPL', start='2018-01-01', end='2025-11-01')
close_data = data[['Close']].values
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_data)

time_step = 60
X, y = [], []
for i in range(len(scaled_data) - time_step - 1):
    X.append(scaled_data[i:(i + time_step), 0])
    y.append(scaled_data[i + time_step, 0])
X, y = np.array(X), np.array(y)
X = X.reshape(X.shape[0], X.shape[1], 1)
y = y.reshape(-1, 1, 1)

train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

class Layer:
    def forward(self, x): pass
    def backward(self, grad): pass
    def update(self, lr): pass

class LSTM(Layer):
    def __init__(self, input_size, hidden_size, return_sequences=True):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.return_sequences = return_sequences
        def init_w(): return np.random.randn(hidden_size, input_size + hidden_size) * 0.1
        self.Wf, self.Wi, self.Wc, self.Wo = init_w(), init_w(), init_w(), init_w()
        self.bf, self.bi, self.bc, self.bo = [np.zeros((hidden_size, 1)) for _ in range(4)]
        self.h, self.c = np.zeros((hidden_size, 1)), np.zeros((hidden_size, 1))
        self.cache = []

    def sigmoid(self, x): return 1 / (1 + np.exp(-x))
    def dsigmoid(self, x): return x * (1 - x)
    def dtanh(self, x): return 1 - x**2

    def forward(self, x_seq):
        h, c = self.h, self.c
        self.cache = []
        outputs = []
        for xt in x_seq:
            x_t = xt.reshape(-1, 1)
            z = np.vstack((h, x_t))
            f = self.sigmoid(np.dot(self.Wf, z) + self.bf)
            i = self.sigmoid(np.dot(self.Wi, z) + self.bi)
            c_hat = np.tanh(np.dot(self.Wc, z) + self.bc)
            c = f * c + i * c_hat
            o = self.sigmoid(np.dot(self.Wo, z) + self.bo)
            h = o * np.tanh(c)
            self.cache.append((z, f, i, c_hat, c, o, h))
            outputs.append(h)
        self.h, self.c = h, c
        return np.array(outputs) if self.return_sequences else outputs[-1]

    def backward(self, dH):
        return np.zeros_like(dH)

    def update(self, lr):
        pass

class Dropout(Layer):
    def __init__(self, rate): self.rate = rate
    def forward(self, x):
        if self.rate == 0: return x
        self.mask = (np.random.rand(*x.shape) > self.rate).astype(float) / (1.0 - self.rate)
        return x * self.mask
    def backward(self, grad): return grad * self.mask
    def update(self, lr): pass

class Dense(Layer):
    def __init__(self, input_size, output_size):
        self.W = np.random.randn(output_size, input_size) * 0.1
        self.b = np.zeros((output_size, 1))
    def forward(self, x):
        self.x = x.reshape(-1,1)
        return np.dot(self.W, self.x) + self.b
    def backward(self, grad):
        self.dw = np.dot(grad, self.x.T)
        self.db = grad
        return np.dot(self.W.T, grad)
    def update(self, lr):
        self.W -= lr * self.dw
        self.b -= lr * self.db

class Sequential:
    def __init__(self, layers): self.layers = layers
    def forward(self, x):
        for layer in self.layers: x = layer.forward(x)
        return x
    def backward(self, grad):
        for layer in reversed(self.layers): grad = layer.backward(grad)
        return grad
    def update(self, lr):
        for layer in self.layers: layer.update(lr)
    def fit(self, X, y, epochs=3, lr=0.001):
        for epoch in range(epochs):
            total_loss = 0
            for i in range(len(X)):
                out = self.forward(X[i])
                loss = np.mean((out - y[i])**2)
                grad = (out - y[i])
                self.backward(grad)
                self.update(lr)
                total_loss += loss
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(X):.6f}")
    def predict(self, X): return np.array([self.forward(x) for x in X])

model = Sequential([
    LSTM(1, 50, return_sequences=True),
    Dropout(0.2),
    LSTM(50, 50, return_sequences=False),
    Dropout(0.2),
    Dense(50, 25),
    Dense(25, 1)
])

print("Bắt đầu huấn luyện mô hình tự cài đặt...")
model.fit(X_train, y_train, epochs=3, lr=0.001)
print("Huấn luyện hoàn tất.")

preds = model.predict(X_test)
preds = scaler.inverse_transform(preds.reshape(-1, 1))
actual = scaler.inverse_transform(y_test.reshape(-1, 1))

plt.figure(figsize=(10, 5))
plt.plot(actual, label="Giá thật")
plt.plot(preds, label="Dự đoán (LSTM tự code)")
plt.legend()
plt.show()


# ==== Phiên bản PyTorch ====
import torch
import torch.nn as nn

data = yf.download('AAPL', start='2018-01-01', end='2024-12-31')
close_prices = data[['Close']].values
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)

time_step = 60
X, y = [], []
for i in range(len(scaled_data) - time_step - 1):
    X.append(scaled_data[i:(i + time_step), 0])
    y.append(scaled_data[i + time_step, 0])
X, y = np.array(X), np.array(y)

train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

X_train = torch.tensor(X_train.reshape(X_train.shape[0], X_train.shape[1], 1)).float()
X_test = torch.tensor(X_test.reshape(X_test.shape[0], X_test.shape[1], 1)).float()
y_train = torch.tensor(y_train).float()
y_test = torch.tensor(y_test).float()

class LSTMSequentialModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)
        self.dropout1 = nn.Dropout(0.2)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size, num_layers=1, batch_first=True)
        self.dropout2 = nn.Dropout(0.2)
        self.fc1 = nn.Linear(hidden_size, 25)
        self.fc2 = nn.Linear(25, 1)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        out, _ = self.lstm2(out)
        out = self.dropout2(out)
        out = out[:, -1, :]
        out = torch.relu(self.fc1(out))
        out = self.fc2(out)
        return out

model = LSTMSequentialModel()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 30
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs.squeeze(), y_train)
    loss.backward()
    optimizer.step()
    if (epoch+1) % 5 == 0:
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_test)
            val_loss = criterion(val_outputs.squeeze(), y_test)
            print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {loss.item():.6f} | Test Loss: {val_loss.item():.6f}")

model.eval()
with torch.no_grad():
    predictions = model(X_test).detach().numpy()

predicted = scaler.inverse_transform(predictions)
actual = scaler.inverse_transform(y_test.reshape(-1, 1))

plt.figure(figsize=(10, 6))
plt.plot(actual, label='Giá thực tế')
plt.plot(predicted, label='Giá dự đoán')
plt.title('Dự đoán giá cổ phiếu bằng LSTM (PyTorch)')
plt.xlabel('Thời gian')
plt.ylabel('Giá (USD)')
plt.legend()
plt.show()
