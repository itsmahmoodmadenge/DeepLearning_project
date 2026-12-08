# Environmental Sustainability Analysis of Deep Learning Models

CSDS4208 Deep Learning group project, College of Computing and Information Sciences.

This project measures how much energy and carbon it costs to train and run deep learning
models, and tests which optimisation strategies cut that cost without losing much accuracy.

* **Module A: Energy and resource tracking.** Three CIFAR-10 classifiers (MLP, VGG-style CNN,
  lightweight depthwise-separable CNN) are trained with TensorFlow/Keras while
  [CodeCarbon](https://codecarbon.io) measures CPU, GPU and RAM energy and CO2e for every epoch.
* **Module B: Trade-offs and optimisation.** The trained models are pruned (50/75/90 % sparsity)
  and quantized to TFLite (fp32, dynamic-range, fp16, int8). Every variant is benchmarked for
  accuracy, size, latency and energy per 1,000 predictions, and Pandas computes the
  sustainable-DL metrics, Pareto front, early-stopping savings and electricity-grid scenarios.
* **Demo app.** A Streamlit app classifies images with any compressed variant and shows the
  footprint dashboard and a yearly-emissions calculator.

## Repository layout

```
app.py                    Streamlit demo (prediction + dashboard + carbon calculator)
src/
  config.py               paths, hyper-parameters, CodeCarbon country, device detection
  data.py                 CIFAR-10 loading, 45k/5k/10k split, tf.data augmentation
  models.py               MLP, VGG-style CNN, lightweight DS-CNN
  tracking.py             CodeCarbon tracker + per-epoch energy callback
  utils.py                seeds, model size, MAC counting, sparsity
  compression.py          gradual magnitude pruning, TFLite quantization, TFLite runner
  module_a_train.py       Module A: tracked training
  module_b_optimize.py    Module B: pruning, quantization, inference benchmark
  analysis.py             Pandas analysis, tables and figures
  diagrams.py             architecture / pipeline diagrams
models/tflite/            deployable quantized models used by the app
results/                  CSV results (raw CodeCarbon logs + analysis tables)
figures/                  figures used in the report
samples/                  CIFAR-10 test images for the demo
report/                   report and IEEE paper builders
```

## Setup

GPU training on native Windows needs TensorFlow 2.10 (the last release with Windows GPU support)
with CUDA 11 / cuDNN 8. These install from pip:

```powershell
python -m venv .venv-gpu
.venv-gpu\Scripts\python -m pip install -r requirements-gpu.txt
```

The NVIDIA wheels put their DLLs under `site-packages/nvidia/*/bin` and `nvidia/cublas/lib/x64`;
add those folders to `PATH` (a small `.pth` file in site-packages does this automatically).
On Linux or WSL2 use `pip install tensorflow[and-cuda]` instead. The code also runs on CPU with
the current TensorFlow/Keras 3 (`requirements-train.txt`).

## Running

```powershell
cd src
python module_a_train.py        # Module A (about 20 min on a GTX 1650)
python module_b_optimize.py     # Module B
python analysis.py              # tables in results/, figures in figures/
python diagrams.py
cd ..
streamlit run app.py
```

CodeCarbon runs in offline mode with `COUNTRY_ISO = "OMN"` (Oman grid, about 544 gCO2e/kWh), so
no IP geolocation request is made. Change it in `src/config.py` for another country.

## Deployment

The app only needs `requirements.txt` (Streamlit + the LiteRT interpreter, no TensorFlow), so
it deploys on Streamlit Community Cloud: create a new app from this repository with `app.py`
as the entry point.
