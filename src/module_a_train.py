"""Module A - train three architectures on CIFAR-10 while tracking energy and CO2.

Outputs
  results/module_a_summary_<device>.csv   one row per model (accuracy, energy, emissions, size, MACs)
  results/module_a_epochs_<device>.csv    per-epoch energy, emissions, loss and accuracy
  results/predictions_<model>_<device>.npy test-set predictions (for confusion matrices)
  models/<model>.keras|.h5      trained models (.h5 from the Keras 2.10 GPU env)
"""
import argparse
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from config import BATCH_SIZE, COUNTRY_ISO, DEVICE, EPOCHS, MODEL_EXT, MODELS_DIR, RESULTS_DIR
from data import load_cifar10, make_train_ds
from models import AUGMENT, BUILDERS, compile_model
from tracking import EpochEnergyCallback, emissions_to_dict, make_tracker
from utils import count_macs, file_size_mb, gzipped_size_mb, set_seed


def train_one(name, data, epochs, batch_size):
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te) = data
    set_seed()
    model = compile_model(BUILDERS[name]())
    print(f"\n=== {name}: {model.count_params():,} parameters ===")

    tracker = make_tracker(f"moduleA_{name}")
    cb = EpochEnergyCallback(tracker, name)
    t0 = time.perf_counter()
    train_ds = make_train_ds(x_tr, y_tr, batch_size, AUGMENT[name])
    model.fit(train_ds, validation_data=(x_val, y_val), epochs=epochs,
              callbacks=[cb], verbose=2)
    train_time = time.perf_counter() - t0

    tracker.start_task(f"{name}_test_eval")
    test_loss, test_acc = model.evaluate(x_te, y_te, batch_size=256, verbose=0)
    probs = model.predict(x_te, batch_size=256, verbose=0)
    eval_data = emissions_to_dict(tracker.stop_task())
    tracker.stop()

    path = MODELS_DIR / f"{name}{MODEL_EXT}"
    model.save(path)
    np.save(RESULTS_DIR / f"predictions_{name}_{DEVICE}.npy", probs.argmax(1))

    epochs_df = pd.DataFrame(cb.rows)
    summary = {
        "model": name,
        "params": model.count_params(),
        "macs_m": count_macs(model) / 1e6,
        "size_mb": file_size_mb(path),
        "gzip_size_mb": gzipped_size_mb(path),
        "epochs": epochs,
        "batch_size": batch_size,
        "train_time_s": train_time,
        "train_energy_kwh": epochs_df["energy_kwh"].sum(),
        "train_emissions_kg": epochs_df["emissions_kg"].sum(),
        "cpu_energy_kwh": epochs_df["cpu_energy_kwh"].sum(),
        "gpu_energy_kwh": epochs_df["gpu_energy_kwh"].sum(),
        "ram_energy_kwh": epochs_df["ram_energy_kwh"].sum(),
        "avg_power_w": epochs_df["energy_kwh"].sum() * 3.6e6 / epochs_df["duration_s"].sum(),
        "best_val_acc": epochs_df["val_accuracy"].max(),
        "test_acc": test_acc,
        "test_loss": test_loss,
        "eval_energy_kwh": eval_data["energy_kwh"],
        "country": COUNTRY_ISO,
        "device": DEVICE,
    }
    print(f"--> {name}: test_acc={test_acc:.4f}  energy={summary['train_energy_kwh'] * 1000:.2f} Wh  "
          f"CO2={summary['train_emissions_kg'] * 1000:.2f} g")
    return summary, epochs_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(BUILDERS))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = ap.parse_args()

    print(f"device: {DEVICE}")
    data = load_cifar10()
    print("train/val/test:", len(data[0][0]), len(data[1][0]), len(data[2][0]))

    summaries, epoch_frames = [], []
    for name in args.models:
        s, e = train_one(name, data, args.epochs, args.batch_size)
        summaries.append(s)
        epoch_frames.append(e)
        # write after each model so partial progress is kept
        pd.DataFrame(summaries).to_csv(RESULTS_DIR / f"module_a_summary_{DEVICE}.csv", index=False)
        pd.concat(epoch_frames).to_csv(RESULTS_DIR / f"module_a_epochs_{DEVICE}.csv", index=False)

    print("\n", pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
