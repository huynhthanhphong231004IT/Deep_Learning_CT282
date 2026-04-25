import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tqdm import tqdm

pairs = [
    ("i am a student", "tôi là sinh viên"),
    ("he is a teacher", "anh ấy là giáo viên"),
    ("she is a doctor", "cô ấy là bác sĩ"),
    ("we are friends", "chúng tôi là bạn"),
    ("they are engineers", "họ là kỹ sư"),
]

def build_tokenizer(sentences, num_words=None):
    tok = tf.keras.preprocessing.text.Tokenizer(filters='', lower=True, num_words=num_words)
    tok.fit_on_texts(sentences)
    return tok

src_texts, tgt_texts = zip(*pairs)
src_tok = build_tokenizer(src_texts)
tgt_tok = build_tokenizer([f"<s> {t} </s>" for t in tgt_texts])

src_seqs = src_tok.texts_to_sequences(src_texts)
tgt_seqs = tgt_tok.texts_to_sequences([f"<s> {t} </s>" for t in tgt_texts])

src_pad = tf.keras.preprocessing.sequence.pad_sequences(src_seqs, padding='post')
tgt_pad = tf.keras.preprocessing.sequence.pad_sequences(tgt_seqs, padding='post')

VOCAB_SRC = len(src_tok.word_index) + 1
VOCAB_TGT = len(tgt_tok.word_index) + 1
EMB_DIM = 128
UNITS = 256

class Encoder(tf.keras.Model):
    def __init__(self, vocab_size, emb_dim, enc_units):
        super().__init__()
        self.emb = layers.Embedding(vocab_size, emb_dim)
        self.gru = layers.GRU(enc_units, return_sequences=True, return_state=True)

    def call(self, x):
        x = self.emb(x)
        output, state = self.gru(x)
        return output, state

class BahdanauAttention(tf.keras.layers.Layer):
    def __init__(self, units):
        super().__init__()
        self.W1 = layers.Dense(units)
        self.W2 = layers.Dense(units)
        self.V = layers.Dense(1)

    def call(self, enc_out, dec_hidden):
        score = self.V(tf.nn.tanh(self.W1(enc_out) + self.W2(tf.expand_dims(dec_hidden, 1))))
        attn_weights = tf.nn.softmax(score, axis=1)
        context = attn_weights * enc_out
        context = tf.reduce_sum(context, axis=1)
        return context, attn_weights

class Decoder(tf.keras.Model):
    def __init__(self, vocab_size, emb_dim, dec_units):
        super().__init__()
        self.emb = layers.Embedding(vocab_size, emb_dim)
        self.gru = layers.GRU(dec_units, return_sequences=True, return_state=True)
        self.fc = layers.Dense(vocab_size)
        self.attn = BahdanauAttention(dec_units)

    def call(self, x, hidden, enc_out):
        context, attn_weights = self.attn(enc_out, hidden)
        x = self.emb(x)
        x = tf.concat([tf.expand_dims(context, 1), x], axis=-1)
        output, state = self.gru(x)
        output = tf.reshape(output, (-1, output.shape[2]))
        x = self.fc(output)
        return x, state

encoder = Encoder(VOCAB_SRC, EMB_DIM, UNITS)
decoder = Decoder(VOCAB_TGT, EMB_DIM, UNITS)
optimizer = tf.keras.optimizers.Adam()
loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction='none')

def loss_fn(real, pred):
    mask = tf.math.not_equal(real, 0)
    loss_ = loss_object(real, pred)
    mask = tf.cast(mask, dtype=loss_.dtype)
    loss_ *= mask
    return tf.reduce_mean(loss_)

EPOCHS = 200

for epoch in range(EPOCHS):
    total_loss = 0
    for src, tgt in zip(src_pad, tgt_pad):
        src = tf.expand_dims(src, 0)
        tgt = tf.expand_dims(tgt, 0)
        loss = 0
        with tf.GradientTape() as tape:
            enc_out, enc_state = encoder(src)
            dec_state = enc_state
            dec_input = tf.expand_dims([tgt_tok.word_index['<s>']], 0)

            for t in range(1, tgt.shape[1]):
                preds, dec_state = decoder(dec_input, dec_state, enc_out)
                loss += loss_fn(tgt[:, t], preds)
                dec_input = tf.expand_dims(tgt[:, t], 0)

        batch_loss = loss / int(tgt.shape[1])
        vars = encoder.trainable_variables + decoder.trainable_variables
        grads = tape.gradient(loss, vars)
        optimizer.apply_gradients(zip(grads, vars))
        total_loss += batch_loss

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}, loss={total_loss.numpy():.3f}")

def translate(sentence):
    src_seq = src_tok.texts_to_sequences([sentence])
    src_seq = tf.keras.preprocessing.sequence.pad_sequences(src_seq, maxlen=src_pad.shape[1], padding='post')
    enc_out, enc_state = encoder(src_seq)
    dec_state = enc_state
    dec_input = tf.expand_dims([tgt_tok.word_index['<s>']], 0)
    result = []

    for _ in range(20):
        preds, dec_state = decoder(dec_input, dec_state, enc_out)
        pred_id = tf.argmax(preds[0]).numpy()
        word = tgt_tok.index_word.get(pred_id, '')
        
        if word == '</s>':
            break
            
        result.append(word)
        dec_input = tf.expand_dims([pred_id], 0)
        
    return " ".join(result)

print("\n== DỊCH MÁY DEMO ==")
print("Input: he is a teacher")
print("Output:", translate("he is a teacher"))