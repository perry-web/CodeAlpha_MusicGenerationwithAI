# src/model_transformer.py
import tensorflow as tf
from tensorflow.keras import layers

def get_positional_encoding(maxlen, dm):
    pos = tf.range(maxlen)[:, tf.newaxis]
    i = tf.range(dm)[tf.newaxis, :]
    angle_rates = 1 / tf.pow(10000., (2 * (i//2)) / tf.cast(dm, tf.float32))
    angle_rads = tf.cast(pos, tf.float32) * angle_rates
    sines = tf.sin(angle_rads[:, 0::2])
    cosines = tf.cos(angle_rads[:, 1::2])
    pos_encoding = tf.concat([sines, cosines], axis=-1)
    return pos_encoding

def build_transformer(vocab_size, seq_length, d_model=256, num_heads=4, ff_dim=512, num_layers=4, dropout=0.1):
    inputs = layers.Input(shape=(seq_length,), dtype="int32")
    x = layers.Embedding(vocab_size, d_model)(inputs)
    pos_encoding = get_positional_encoding(seq_length, d_model)
    x = x + pos_encoding
    for _ in range(num_layers):
        # Multi-head self-attention
        attn_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model//num_heads)(x, x)
        attn_output = layers.Dropout(dropout)(attn_output)
        out1 = layers.LayerNormalization(epsilon=1e-6)(x + attn_output)
        ffn = layers.Dense(ff_dim, activation="relu")(out1)
        ffn = layers.Dense(d_model)(ffn)
        x = layers.LayerNormalization(epsilon=1e-6)(out1 + ffn)
    outputs = layers.Dense(vocab_size, activation="softmax")(x[:, -1, :])  # predict next token
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy")
    return model
