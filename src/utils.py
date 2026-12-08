"""Small helpers: reproducibility, model size, MAC (multiply-accumulate) counting."""
import gzip
import os
import random
import tempfile

import numpy as np
import keras
import tensorflow as tf

from config import SEED


def set_seed(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def file_size_mb(path):
    return os.path.getsize(path) / 1e6


def gzipped_size_mb(path):
    """Size after gzip: shows the storage benefit of sparse (pruned) weights."""
    with open(path, "rb") as f:
        raw = f.read()
    return len(gzip.compress(raw, compresslevel=9)) / 1e6


def keras_model_size_mb(model):
    """Size of the float32 weights file (no optimizer state), raw and gzipped."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.weights.h5")
        model.save_weights(p)
        return file_size_mb(p), gzipped_size_mb(p)


def count_macs(model):
    """Approximate multiply-accumulate operations for one forward pass."""
    macs = 0
    for layer in _flat_layers(model):
        if isinstance(layer, keras.layers.DepthwiseConv2D):
            _, h, w, c = layer.output.shape
            k = layer.kernel_size[0] * layer.kernel_size[1]
            macs += h * w * c * k
        elif isinstance(layer, keras.layers.Conv2D):
            _, h, w, cout = layer.output.shape
            cin = layer.input.shape[-1]
            k = layer.kernel_size[0] * layer.kernel_size[1]
            macs += h * w * cout * cin * k
        elif isinstance(layer, keras.layers.Dense):
            macs += layer.input.shape[-1] * layer.units
    return int(macs)


def _flat_layers(model):
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            yield from _flat_layers(layer)
        else:
            yield layer


def weight_sparsity(model):
    """Fraction of zero weights in Conv/Dense kernels."""
    total = zeros = 0
    for layer in _flat_layers(model):
        for w in prunable_kernels(layer):
            v = w.numpy()
            total += v.size
            zeros += int((v == 0).sum())
    return zeros / max(total, 1)


def prunable_kernels(layer):
    if isinstance(layer, keras.layers.DepthwiseConv2D):
        return [layer.depthwise_kernel]
    if isinstance(layer, (keras.layers.Conv2D, keras.layers.Dense)):
        return [layer.kernel]
    return []
