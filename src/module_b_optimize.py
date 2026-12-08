"""Module B - optimization strategies and their environmental trade-offs.

1. Gradual magnitude pruning of trained models (50 / 75 / 90 % sparsity), with the
   energy cost of the pruning fine-tune measured by CodeCarbon.
2. Post-training quantization to TFLite (fp32, dynamic-range, fp16, full int8).
3. Inference benchmark of every variant: accuracy, size, latency and energy per
   1,000 predictions.

Outputs
  results/module_b_pruning.csv   pruning fine-tune cost and resulting accuracy
  results/module_b_variants.csv  every deployable variant (accuracy, size, latency, energy)
  models/tflite/*.tflite         the converted models (used by the demo app)
"""
import argparse
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import keras

from compression import QUANT_MODES, MagnitudePruning, TFLiteRunner, to_tflite
from config import (BATCH_SIZE, MODEL_EXT, INFERENCE_REPEATS, MODELS_DIR, PRUNE_FINETUNE_EPOCHS,
                    PRUNE_SPARSITIES, RESULTS_DIR)
from data import load_cifar10, make_train_ds
from models import AUGMENT, compile_model
from tracking import emissions_to_dict, make_tracker
from utils import gzipped_size_mb, keras_model_size_mb, set_seed, weight_sparsity

TFLITE_DIR = MODELS_DIR / "tflite"
TFLITE_DIR.mkdir(exist_ok=True)


def prune_model(name, sparsity, data, tracker):
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te) = data
    set_seed()
    model = load_any(name)
    compile_model(model, lr=1e-4)
    steps = PRUNE_FINETUNE_EPOCHS * int(np.ceil(len(x_tr) / BATCH_SIZE))
    pruner = MagnitudePruning(sparsity, steps)

    tag = f"{name}_pruned{int(sparsity * 100)}"
    print(f"\n=== pruning {tag} ===")
    tracker.start_task(f"prune_{tag}")
    model.fit(make_train_ds(x_tr, y_tr, BATCH_SIZE, AUGMENT[name]), validation_data=(x_val, y_val),
              epochs=PRUNE_FINETUNE_EPOCHS, callbacks=[pruner], verbose=2)
    cost = emissions_to_dict(tracker.stop_task())
    _, acc = model.evaluate(x_te, y_te, batch_size=256, verbose=0)
    path = MODELS_DIR / f"{tag}{MODEL_EXT}"
    model.save(path)
    row = {"model": name, "variant": tag, "target_sparsity": sparsity,
           "actual_sparsity": weight_sparsity(model), "test_acc": acc,
           "finetune_energy_kwh": cost["energy_kwh"], "finetune_emissions_kg": cost["emissions_kg"],
           "finetune_time_s": cost["duration_s"], "gzip_size_mb": gzipped_size_mb(path)}
    print(f"--> {tag}: acc={acc:.4f} sparsity={row['actual_sparsity']:.2%} "
          f"energy={cost['energy_kwh'] * 1000:.2f} Wh")
    return model, tag, row


def load_any(tag):
    """Load a model saved by either environment (.keras from Keras 3, .h5 from Keras 2.10)."""
    class DepthwiseConv2DCompat(keras.layers.DepthwiseConv2D):
        def __init__(self, *args, groups=None, **kwargs):     # Keras 2 configs carry 'groups'
            super().__init__(*args, **kwargs)

    for ext in (MODEL_EXT, ".keras", ".h5"):
        p = MODELS_DIR / f"{tag}{ext}"
        if p.exists():
            return keras.models.load_model(p, compile=False,
                                           custom_objects={"DepthwiseConv2D": DepthwiseConv2DCompat})
    raise FileNotFoundError(tag)


def benchmark(predict_fn, x, y, tracker, task_name):
    """Accuracy plus latency and energy of INFERENCE_REPEATS passes over the test set."""
    predict_fn(x[:500])                                   # warm-up
    tracker.start_task(task_name)
    t0 = time.perf_counter()
    for _ in range(INFERENCE_REPEATS):
        probs = predict_fn(x)
    elapsed = time.perf_counter() - t0
    e = emissions_to_dict(tracker.stop_task())
    n = INFERENCE_REPEATS * len(x)
    return {"test_acc": float((probs.argmax(1) == y).mean()),
            "latency_ms_per_img": 1000 * elapsed / n,
            "throughput_img_s": n / elapsed,
            "energy_wh_per_1k": e["energy_kwh"] * 1000 / n * 1000,
            "emissions_mg_per_1k": e["emissions_kg"] * 1e6 / n * 1000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["baseline_cnn", "light_cnn", "mlp"])
    ap.add_argument("--prune", nargs="+", default=["baseline_cnn", "light_cnn"])
    ap.add_argument("--skip-prune", action="store_true",
                    help="load pruned models from models/ instead of pruning again")
    args = ap.parse_args()

    data = load_cifar10()
    (x_tr, _), _, (x_te, y_te) = data
    rep = x_tr[np.random.default_rng(0).choice(len(x_tr), 300, replace=False)]
    tracker = make_tracker("moduleB")

    # ---- 1. pruning
    keras_models, prune_rows = {}, []
    for name in args.models:
        keras_models[name] = load_any(name)
    if args.skip_prune:          # reuse pruned models saved by an earlier run
        for name in args.prune:
            for s in PRUNE_SPARSITIES:
                tag = f"{name}_pruned{int(s * 100)}"
                keras_models[tag] = load_any(tag)
    for name in ([] if args.skip_prune else args.prune):
        for s in PRUNE_SPARSITIES:
            m, tag, row = prune_model(name, s, data, tracker)
            keras_models[tag] = m
            prune_rows.append(row)
            pd.DataFrame(prune_rows).to_csv(RESULTS_DIR / "module_b_pruning.csv", index=False)

    # ---- 2 + 3. quantization and inference benchmark
    rows = []
    for tag, model in keras_models.items():
        base = tag.split("_pruned")[0]
        sparsity = float(tag.split("_pruned")[1]) / 100 if "_pruned" in tag else 0.0
        size, gz = keras_model_size_mb(model)
        r = benchmark(lambda x: model.predict(x, batch_size=250, verbose=0), x_te, y_te,
                      tracker, f"infer_{tag}_keras")
        rows.append({"variant": f"{tag} | keras-fp32", "base_model": base, "sparsity": sparsity,
                     "format": "keras", "quant": "none", "size_mb": size, "gzip_size_mb": gz, **r})
        print(f"{tag:28s} keras      acc={r['test_acc']:.4f} size={size:.2f}MB")

        modes = QUANT_MODES if sparsity == 0 else ["fp32", "int8"]
        for mode in modes:
            blob = to_tflite(model, mode, rep)
            path = TFLITE_DIR / f"{tag}_{mode}.tflite"
            path.write_bytes(blob)
            runner = TFLiteRunner(blob)
            r = benchmark(runner.predict, x_te, y_te, tracker, f"infer_{tag}_{mode}")
            rows.append({"variant": f"{tag} | tflite-{mode}", "base_model": base, "sparsity": sparsity,
                         "format": "tflite", "quant": mode, "size_mb": len(blob) / 1e6,
                         "gzip_size_mb": gzipped_size_mb(path), **r})
            print(f"{tag:28s} tflite-{mode:7s} acc={r['test_acc']:.4f} size={len(blob) / 1e6:.3f}MB "
                  f"lat={r['latency_ms_per_img']:.3f}ms")
            pd.DataFrame(rows).to_csv(RESULTS_DIR / "module_b_variants.csv", index=False)

    tracker.stop()
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
