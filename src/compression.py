"""Model compression: magnitude pruning (Keras 3 compatible) and TFLite quantization."""
import numpy as np
import keras
import tensorflow as tf

from utils import _flat_layers, prunable_kernels


# --------------------------------------------------------------------------- pruning
def prunable_variables(model):
    """All Conv/Dense kernels except the final classifier layer."""
    layers = [l for l in _flat_layers(model) if prunable_kernels(l)]
    return [w for l in layers[:-1] for w in prunable_kernels(l)]


class MagnitudePruning(keras.callbacks.Callback):
    """Gradual magnitude pruning (Zhu & Gupta, 2017).

    Sparsity follows s_t = s_f * (1 - (1 - t/T)^3) and is reached at 70% of training,
    after which masks are frozen and the remaining weights are fine-tuned.
    Weights with the smallest |w| in each layer are set to zero after every batch.
    """

    def __init__(self, target_sparsity, total_steps, update_every=50):
        super().__init__()
        self.target = target_sparsity
        self.end_step = max(1, int(0.7 * total_steps))
        self.update_every = update_every
        self.step = 0
        self.masks = None

    def _sparsity_at(self, step):
        frac = min(step / self.end_step, 1.0)
        return self.target * (1 - (1 - frac) ** 3)

    def _update_masks(self, sparsity):
        self.masks = []
        for w in self.vars:
            v = np.abs(w.numpy())
            k = int(sparsity * v.size)
            if k == 0:
                mask = np.ones_like(v)
            else:
                thresh = np.partition(v.ravel(), k - 1)[k - 1]
                mask = (v > thresh).astype(v.dtype)
            self.masks.append(tf.constant(mask))

    def _apply(self):
        for w, m in zip(self.vars, self.masks):
            w.assign(w * m)

    def on_train_begin(self, logs=None):
        self.vars = prunable_variables(self.model)
        self._update_masks(0.0)

    def on_train_batch_end(self, batch, logs=None):
        self.step += 1
        if self.step <= self.end_step and (self.step % self.update_every == 0
                                           or self.step == self.end_step):
            self._update_masks(self._sparsity_at(self.step))
        self._apply()

    def on_train_end(self, logs=None):
        if self.step < self.end_step:          # schedule cut short: jump to the target
            self._update_masks(self.target)
        self._apply()


# --------------------------------------------------------------------------- quantization
QUANT_MODES = ["fp32", "dynamic", "fp16", "int8"]


def to_tflite(model, mode, rep_data=None):
    """Convert a Keras model to TFLite with the given post-training quantization mode."""
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if mode == "dynamic":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    elif mode == "fp16":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    elif mode == "int8":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]

        def rep():
            for i in range(0, len(rep_data)):
                yield [rep_data[i:i + 1]]
        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.uint8
        conv.inference_output_type = tf.uint8
    return conv.convert()


class TFLiteRunner:
    """Batched TFLite inference that handles uint8 input/output quantization."""

    def __init__(self, model_bytes, batch=250, threads=None):
        self.itp = tf.lite.Interpreter(model_content=model_bytes, num_threads=threads)
        inp = self.itp.get_input_details()[0]
        self.itp.resize_tensor_input(inp["index"], [batch, 32, 32, 3])
        self.itp.allocate_tensors()
        self.inp = self.itp.get_input_details()[0]
        self.out = self.itp.get_output_details()[0]
        self.batch = batch

    def _prep(self, x):
        if self.inp["dtype"] == np.uint8:
            scale, zero = self.inp["quantization"]
            return np.clip(np.round(x / scale + zero), 0, 255).astype(np.uint8)
        return x.astype(np.float32)

    def predict(self, x):
        preds = []
        n = len(x)
        for i in range(0, n, self.batch):
            xb = x[i:i + self.batch]
            pad = self.batch - len(xb)
            if pad:
                xb = np.concatenate([xb, np.zeros((pad,) + xb.shape[1:], xb.dtype)])
            self.itp.set_tensor(self.inp["index"], self._prep(xb))
            self.itp.invoke()
            out = self.itp.get_tensor(self.out["index"])
            preds.append(out[:len(out) - pad] if pad else out)
        out = np.concatenate(preds)
        if self.out["dtype"] == np.uint8:
            scale, zero = self.out["quantization"]
            out = (out.astype(np.float32) - zero) * scale
        return out
