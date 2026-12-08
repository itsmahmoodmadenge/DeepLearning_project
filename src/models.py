"""Model architectures compared in Module A.

* mlp          - fully connected baseline (many parameters, no spatial bias)
* baseline_cnn - VGG-style CNN with batch normalisation and dropout
* light_cnn    - MobileNet-style CNN built from depthwise-separable convolutions
"""
import keras
from keras import layers

from config import LEARNING_RATE


def build_mlp(num_classes=10):
    return keras.Sequential([
        keras.Input((32, 32, 3)),
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ], name="mlp")


def _conv_block(x, filters, dropout):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    return layers.Dropout(dropout)(x)


def build_baseline_cnn(num_classes=10):
    inp = keras.Input((32, 32, 3))
    x = _conv_block(inp, 32, 0.2)
    x = _conv_block(x, 64, 0.3)
    x = _conv_block(x, 128, 0.4)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="baseline_cnn")


def _ds_block(x, filters, stride):
    x = layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU(6.0)(x)
    x = layers.Conv2D(filters, 1, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU(6.0)(x)


def build_light_cnn(num_classes=10):
    inp = keras.Input((32, 32, 3))
    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU(6.0)(x)
    for filters, stride in [(64, 1), (64, 2), (128, 1), (128, 2), (256, 1), (256, 2)]:
        x = _ds_block(x, filters, stride)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="light_cnn")


BUILDERS = {"mlp": build_mlp, "baseline_cnn": build_baseline_cnn, "light_cnn": build_light_cnn}
# CNNs are trained with flip + shift augmentation (done in the tf.data pipeline, see data.py)
AUGMENT = {"mlp": False, "baseline_cnn": True, "light_cnn": True}


def compile_model(model, lr=LEARNING_RATE):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model
