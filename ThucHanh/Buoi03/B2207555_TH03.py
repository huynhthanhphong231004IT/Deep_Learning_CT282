import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
import random
from ultralytics import YOLO
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras import utils
from numpy import argmax
from sklearn.metrics import confusion_matrix, accuracy_score
path = "./Dataset/"
save_path = "./Dataset_Cropped/"  

categories = ["dogs", "panda", "cats"]
HEIGHT, WIDTH, N_CHANNELS = 128, 128, 3
EPOCHS = 5
BATCH_SIZE = 32

os.makedirs(save_path, exist_ok=True)
for c in categories:
    os.makedirs(os.path.join(save_path, c), exist_ok=True)

yolo_model = YOLO("yolov8n.pt")

for k, category in enumerate(categories):
    folder = os.path.join(path, category)
    save_folder = os.path.join(save_path, category)
    for i, f in enumerate(os.listdir(folder)):
        image_path = os.path.join(folder, f)
        img = cv2.imread(image_path)
        if img is None:
            continue

        results = yolo_model(img, verbose=False)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        cls = results[0].boxes.cls.cpu().numpy()

        detected = False
        for box, c in zip(boxes, cls):
            if int(c) in [15, 16, 21]: 
                x1, y1, x2, y2 = map(int, box)
                crop = img[y1:y2, x1:x2]
                crop = cv2.resize(crop, (WIDTH, HEIGHT))
                save_name = os.path.join(save_folder, f"crop_{i}.jpg")
                cv2.imwrite(save_name, crop)
                detected = True
                break

        if not detected:
            img = cv2.resize(img, (WIDTH, HEIGHT))
            save_name = os.path.join(save_folder, f"orig_{i}.jpg")
            cv2.imwrite(save_name, img)

print("Đã crop và lưu toàn bộ ảnh vào thư mục:", save_path)

data, labels = [], []
for k, category in enumerate(categories):
    folder = os.path.join(save_path, category)
    for f in os.listdir(folder):
        image_path = os.path.join(folder, f)
        img = cv2.imread(image_path)
        if img is not None:
            data.append(cv2.resize(img, (WIDTH, HEIGHT)))
            labels.append(k)

data = np.array(data, dtype="float32") / 255.0
labels = np.array(labels)

trainX, testX, trainY, testY = train_test_split(data, labels, test_size=0.2, random_state=42)
trainY = utils.to_categorical(trainY, len(categories))

model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(HEIGHT, WIDTH, N_CHANNELS)),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(len(categories), activation="softmax")
])

model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.summary()


history = model.fit(trainX, trainY, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.1, verbose=1)


pred = model.predict(testX)
predictions = argmax(pred, axis=1)

cm = confusion_matrix(testY, predictions)

fig = plt.figure()
ax = fig.add_subplot(111)
cax = ax.matshow(cm)
plt.title("Ma trận nhầm lẫn của model (YOLO + CNN)")
fig.colorbar(cax)
ax.set_xticks(range(len(categories)))
ax.set_yticks(range(len(categories)))
ax.set_xticklabels(categories, rotation=45, ha='right')
ax.set_yticklabels(categories)

for i in range(len(categories)):
    for j in range(len(categories)):
        ax.text(i, j, cm[j, i], va='center', ha='center')

plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

accuracy = accuracy_score(testY, predictions)
print("Độ chính xác: %.2f%%" % (accuracy * 100.0))
