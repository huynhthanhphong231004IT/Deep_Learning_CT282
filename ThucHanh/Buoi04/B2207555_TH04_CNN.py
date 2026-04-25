# ===
# 1. Chuẩn bị dữ liệu (Imports and Data Prep)
# ===
import numpy as np
import cv2
import os
import random
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# ===
# Đường dẫn dữ liệu
# !!! QUAN TRỌNG: Bạn cần thay đổi đường dẫn này trỏ đến thư mục của bạn
# ===
path = "./Buoi04/Dataset/" # [cite: 15]
categories = ['dog', 'cats', 'panda'] # [cite: 16]

# Kích thước ảnh
height, width, N_CHANNELS = 64, 64, 3 # [cite: 17, 20]

# ===
# Tải ảnh và gán nhãn
# ===
data, labels = [], [] # 
print(f"Loading images from: {path}")

for k, category in enumerate(categories): # 
    folder_path = os.path.join(path, category) # [cite: 22]
    if not os.path.exists(folder_path):
        print(f"Cảnh báo: Không tìm thấy đường dẫn {folder_path}")
        continue
        
    for f in os.listdir(folder_path): # [cite: 22]
        img_path = os.path.join(folder_path, f) # [cite: 23]
        try:
            img = cv2.imread(img_path) # [cite: 24]
            if img is None: # [cite: 25]
                print(f"Cảnh báo: Không thể đọc ảnh {img_path}")
                continue # [cite: 26]
            img = cv2.resize(img, (width, height)) # [cite: 27]
            data.append(img) # [cite: 28]
            labels.append(k) # [cite: 29]
        except Exception as e:
            print(f"Lỗi khi xử lý ảnh {img_path}: {e}")

if not data:
    print("Lỗi: Không tải được dữ liệu. Vui lòng kiểm tra lại 'path' và cấu trúc thư mục.")
    exit()

# Chuyển thành mảng NumPy và chuẩn hóa
data = np.array(data, dtype="float32") / 255.0 # [cite: 31, 33]
labels = np.array(labels) # [cite: 32, 33]

# Chia train/test
(trainx, testX, trainy, testy) = train_test_split(data, labels, test_size=0.2, random_state=42) # [cite: 35, 36]

# Chuyển nhãn sang categorical cho CNN
trainy_cat = to_categorical(trainy, len(categories)) # [cite: 37]
testy_cat = to_categorical(testy, len(categories)) # [cite: 38]

print(f"Kích thước tập Train (ảnh): {trainx.shape}") # [cite: 39]
print(f"Kích thước tập Test (ảnh): {testX.shape}") # [cite: 39]
print(f"Kích thước tập Train (nhãn): {trainy.shape}")
print(f"Kích thước tập Test (nhãn): {testy.shape}")

# ===
# 2. Xây CNN để trích đặc trưng
# ===
model = Sequential([
    Conv2D(32, (2,2), activation='relu', input_shape=(height, width, N_CHANNELS)), # [cite: 45]
    MaxPooling2D(pool_size=(2,2)), # [cite: 46]
    Conv2D(32, (2,2), activation='relu'), # [cite: 47]
    MaxPooling2D(pool_size=(2,2)), # [cite: 48]
    Dropout(0.25), # [cite: 49]
    Flatten(), # [cite: 50]
    # Đặt tên cho layer đặc trưng để lấy output 
    Dense(128, activation='relu', name='feature_layer'), # [cite: 51]
    Dropout(0.5), # [cite: 52]
    Dense(len(categories), activation='softmax') # [cite: 53]
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy']) # [cite: 54]
model.summary() # [cite: 54]

# Train model (chỉ vài epoch để lấy đặc trưng)
print("\nĐang huấn luyện CNN...")
model.fit(trainx, trainy_cat, epochs=3, batch_size=64, verbose=1) # 

# ===
# 3. Tạo model trích đặc trưng
# ===
feature_extractor = Model(
    inputs=model.inputs, # [cite: 66]
    outputs=model.get_layer('feature_layer').output # [cite: 67]
)

# Trích đặc trưng
print("\nĐang trích xuất đặc trưng...")
X_train_features = feature_extractor.predict(trainx)
X_test_features = feature_extractor.predict(testX)

print(f"Kích thước đặc trưng tập Train: {X_train_features.shape}")
print(f"Kích thước đặc trưng tập Test: {X_test_features.shape}")

# ===
# 4. Huấn luyện mô hình SVM
# ===
print("\nĐang huấn luyện SVM...")
svm_clf = SVC(kernel='rbf', C=100000, gamma=0.001) # [cite: 73, 74] 
# Dùng trainy (nhãn gốc, 0 hoặc 1) chứ không dùng trainy_cat
svm_clf.fit(X_train_features, trainy) # [cite: 75]

# Dự đoán
print("Đang dự đoán với SVM...")
y_pred = svm_clf.predict(X_test_features) # [cite: 77, 78]

# ===
# 5. Đánh giá
# ===
acc = accuracy_score(testy, y_pred) # [cite: 84]
print(f"Accuracy with SVM on CNN features: {acc * 100:.2f}%") # [cite: 85]

# Vẽ Confusion Matrix
print("Đang vẽ Confusion Matrix...")
cm = confusion_matrix(testy, y_pred) # [cite: 86]
plt.figure(figsize=(6, 6))
plt.imshow(cm, cmap='Blues') # [cite: 87]
plt.title("Confusion Matrix (CNN + SVM)") # [cite: 88]
plt.xlabel("Predicted") # [cite: 89]
plt.ylabel("True") # [cite: 90]
plt.xticks(np.arange(len(categories)), categories) # [cite: 91]
plt.yticks(np.arange(len(categories)), categories) # [cite: 92]

# Thêm text
for i in range(len(categories)): #
    for j in range(len(categories)): 
        plt.text(j, i, cm[i, j], ha="center", va="center", color="red") # [cite: 95]
        
plt.show() # [cite: 96]