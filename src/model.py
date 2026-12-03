"""Frozen MobileNetV2 feature extractor and trainable classification head."""
import tensorflow as tf
from dataset import SIZE, CLASSES


def build_extractor():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(SIZE, SIZE, 3), include_top=False, weights="imagenet", pooling="avg")
    base.trainable = False
    inputs = tf.keras.Input(shape=(SIZE, SIZE, 3), name="rgb_0_255")
    normalized = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    features = base(normalized, training=False)
    extractor = tf.keras.Model(inputs, features, name="mobilenetv2_features")
    extractor.trainable = False
    return extractor


def build_head(feature_dim, seed):
    inputs = tf.keras.Input(shape=(feature_dim,))
    x = tf.keras.layers.Dropout(0.2, seed=seed)(inputs)
    x = tf.keras.layers.Dense(128, activation="relu",
                              kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    head = tf.keras.Model(inputs, outputs, name="saferoute_head")
    head.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return head


def combine(extractor, head):
    inputs = tf.keras.Input(shape=(SIZE, SIZE, 3), name="rgb_image")
    return tf.keras.Model(inputs, head(extractor(inputs, training=False), training=False),
                          name="SafeRoute")
