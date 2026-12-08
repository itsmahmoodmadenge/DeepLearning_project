"""CIFAR-10 loading and splitting.

Reads the extracted python batches from KERAS_HOME/datasets when they exist (works the
same under Keras 2 and Keras 3 without a re-download); otherwise falls back to Keras.
"""
import os
import pickle
from pathlib import Path

import numpy as np

from config import SEED, VAL_SIZE


def _find_local():
    base = Path(os.environ.get("KERAS_HOME", Path.home() / ".keras")) / "datasets"
    for d in (base / "cifar-10-batches-py", base / "cifar-10-batches-py-target" / "cifar-10-batches-py"):
        if (d / "test_batch").exists():
            return d
    return None


def _read_batch(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return x, np.array(d[b"labels"])


def _raw_cifar10():
    d = _find_local()
    if d is None:
        import keras
        return keras.datasets.cifar10.load_data()
    parts = [_read_batch(d / f"data_batch_{i}") for i in range(1, 6)]
    x_tr = np.concatenate([p[0] for p in parts])
    y_tr = np.concatenate([p[1] for p in parts])
    return (x_tr, y_tr), _read_batch(d / "test_batch")


def make_train_ds(x, y, batch_size, augment, seed=SEED):
    """Shuffled tf.data pipeline; optional random horizontal flip + up to 4-pixel shift.

    Augmentation runs in the input pipeline on the CPU instead of Keras preprocessing
    layers, which fall back to a very slow while_loop on the GPU in TF 2.10.
    """
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((x, y)).shuffle(len(x), seed=seed,
                                                           reshuffle_each_iteration=True)
    if augment:
        def aug(img, label):
            img = tf.image.random_flip_left_right(img)
            img = tf.pad(img, [[4, 4], [4, 4], [0, 0]], mode="REFLECT")
            img = tf.image.random_crop(img, [32, 32, 3])
            return img, label
        ds = ds.map(aug, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_cifar10():
    """Return (x_train, y_train), (x_val, y_val), (x_test, y_test) scaled to [0, 1]."""
    (x_tr, y_tr), (x_te, y_te) = _raw_cifar10()
    x_tr = x_tr.astype("float32") / 255.0
    x_te = x_te.astype("float32") / 255.0
    y_tr, y_te = np.asarray(y_tr).flatten(), np.asarray(y_te).flatten()

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(x_tr))
    val_idx, tr_idx = idx[:VAL_SIZE], idx[VAL_SIZE:]
    return (x_tr[tr_idx], y_tr[tr_idx]), (x_tr[val_idx], y_tr[val_idx]), (x_te, y_te)
