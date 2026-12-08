"""Shared configuration for the Green Deep Learning project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# keep the CIFAR-10 download cache next to the project (C: is nearly full on the dev machine)
os.environ.setdefault("KERAS_HOME", str(ROOT.parent / "keras_home"))
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"
for _d in (RESULTS_DIR, FIGURES_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42

# The project runs in two environments:
#   * CPU : TensorFlow 2.21 / Keras 3 (native Windows has no TF GPU support after 2.10)
#   * GPU : TensorFlow 2.10 / Keras 2.10 with CUDA 11.2 + cuDNN 8 on the GTX 1650
import tensorflow as _tf
import keras as _keras

_gpus = _tf.config.list_physical_devices("GPU")
for _g in _gpus:                      # the 4 GB GTX 1650 is shared with the display
    _tf.config.experimental.set_memory_growth(_g, True)
DEVICE = "gpu" if _gpus else "cpu"
KERAS3 = int(_keras.__version__.split(".")[0]) >= 3
MODEL_EXT = ".keras" if KERAS3 else ".h5"

# CodeCarbon runs offline with a fixed country so no IP geolocation call is made.
# Change this to your own ISO-3 country code to use another grid's carbon intensity.
COUNTRY_ISO = "OMN"          # Oman: ~544 gCO2e/kWh (CodeCarbon global energy mix)
MEASURE_POWER_SECS = 2

# Training hyper-parameters (Module A)
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
VAL_SIZE = 5000

# Module B
PRUNE_SPARSITIES = [0.5, 0.75, 0.9]
PRUNE_FINETUNE_EPOCHS = 4
INFERENCE_REPEATS = 3        # passes over the test set when measuring inference energy

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
