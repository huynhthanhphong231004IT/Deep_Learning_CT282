import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from datasets import load_dataset
from sklearn.model_selection import train_test_split

dataset = load_dataset("imdb")

train_texts = dataset["train"]["text"]
train_labels = dataset["train"]["label"]
test_texts = dataset["test"]["text"]
test_labels = dataset["test"]["label"]

print(f"Số mẫu huấn luyện: {len(train_texts)}")
print(f"Mẫu đầu tiên: \n{train_texts[0][:200]}, label={train_labels[0]}")

VOCAB_SIZE = 20000
MAX_LEN = 200

tokenizer = tf.keras.preprocessing.text.Tokenizer(num_words=VOCAB_SIZE, oov_token="<UNK>")
tokenizer.fit_on_texts(train_texts)

X_train = tokenizer.texts_to_sequences(train_texts)
X_test = tokenizer.texts_to_sequences(test_texts)

X_train = tf.keras.preprocessing.sequence.pad_sequences(X_train, maxlen=MAX_LEN, padding='post')
X_test = tf.keras.preprocessing.sequence.pad_sequences(X_test, maxlen=MAX_LEN, padding='post')

y_train = np.array(train_labels)
y_test = np.array(test_labels)

print(f"Dữ liệu sau mã hoá: {X_train.shape}, nhãn: {y_train.shape}")

X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=42)

model = models.Sequential([
    layers.Embedding(VOCAB_SIZE, 128, input_length=MAX_LEN),
    layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
    layers.GlobalMaxPooling1D(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

BATCH_SIZE = 128
EPOCHS = 3

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

loss, acc = model.evaluate(X_test, y_test, batch_size=BATCH_SIZE)
print(f"\nĐộ chính xác trên tập test: {acc:.3f}")

sample_texts = [
    "This movie was fantastic, I loved every minute of it!",
    "What a terrible film, waste of time."
]

sample_seq = tokenizer.texts_to_sequences(sample_texts)
sample_pad = tf.keras.preprocessing.sequence.pad_sequences(sample_seq, maxlen=MAX_LEN, padding='post')
preds = model.predict(sample_pad)

for t, p in zip(sample_texts, preds):
    print(f"{t}\n Sentiment: {'Positive' if p > 0.5 else 'Negative'} ({p[0]:.3f})\n")