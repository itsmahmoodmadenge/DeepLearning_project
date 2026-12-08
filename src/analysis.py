"""Pandas analysis of Module A + B results: sustainable-DL metrics, scenarios and figures.

Outputs
  results/table_*.csv    tables used in the report
  figures/*.png          figures used in the report and the demo app
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import codecarbon

from config import CLASS_NAMES, COUNTRY_ISO, FIGURES_DIR, RESULTS_DIR

# Categorical palette (fixed order, validated for colour-vision deficiency)
C = {"baseline_cnn": "#257de0", "light_cnn": "#f47230", "mlp": "#00b894"}
LABEL = {"baseline_cnn": "VGG-style CNN", "light_cnn": "Light DS-CNN", "mlp": "MLP"}
GRAY, TEXT = "#9c9c9c", "#191919"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": GRAY, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": TEXT,
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(FIGURES_DIR / f"{name}.png")
    plt.close(fig)


def carbon_intensities():
    p = os.path.join(os.path.dirname(codecarbon.__file__), "data", "private_infra",
                     "global_energy_mix.json")
    mix = json.load(open(p))
    countries = ["NOR", "FRA", "SWE", "BRA", "GBR", "USA", "DEU", "ARE", "SAU", "OMN",
                 "CHN", "IND", "AUS", "ZAF"]
    return pd.DataFrame([{"iso": c, "country": mix[c]["country_name"],
                          "g_per_kwh": mix[c]["carbon_intensity"]} for c in countries if c in mix])


def grid_kg_per_kwh():
    ci = carbon_intensities().set_index("iso")["g_per_kwh"]
    return ci[COUNTRY_ISO] / 1000


# ----------------------------------------------------------------------------- Module A
def module_a():
    devices = [d for d in ("gpu", "cpu") if (RESULTS_DIR / f"module_a_summary_{d}.csv").exists()]
    primary = devices[0]                     # GPU run is the main result when it exists
    s_all = pd.concat([pd.read_csv(RESULTS_DIR / f"module_a_summary_{d}.csv") for d in devices])
    s_all["energy_wh"] = s_all["train_energy_kwh"] * 1000
    s_all["co2_g"] = s_all["train_emissions_kg"] * 1000
    s_all["acc_per_wh"] = s_all["test_acc"] * 100 / s_all["energy_wh"]     # accuracy points per Wh
    s_all["g_co2_per_acc_pt"] = s_all["co2_g"] / (s_all["test_acc"] * 100)
    s_all["wh_per_epoch"] = s_all["energy_wh"] / s_all["epochs"]
    s_all["s_per_epoch"] = s_all["train_time_s"] / s_all["epochs"]
    s = s_all[s_all["device"] == primary].reset_index(drop=True)
    e = pd.read_csv(RESULTS_DIR / f"module_a_epochs_{primary}.csv")
    s.to_csv(RESULTS_DIR / "table_module_a.csv", index=False)

    if len(devices) == 2:
        cmp_ = s_all.pivot(index="model", columns="device",
                           values=["test_acc", "s_per_epoch", "wh_per_epoch", "avg_power_w"])
        cmp_.columns = [f"{a}_{b}" for a, b in cmp_.columns]
        cmp_["speedup_x"] = cmp_["s_per_epoch_cpu"] / cmp_["s_per_epoch_gpu"]
        cmp_["energy_ratio_cpu_over_gpu"] = cmp_["wh_per_epoch_cpu"] / cmp_["wh_per_epoch_gpu"]
        cmp_.to_csv(RESULTS_DIR / "table_cpu_vs_gpu.csv")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        dev_c = {"cpu": "#9c9c9c", "gpu": "#257de0"}
        x = np.arange(len(cmp_))
        for i, d in enumerate(("cpu", "gpu")):
            for ax, col in zip(axes, ("s_per_epoch", "wh_per_epoch")):
                bars = ax.bar(x + (i - 0.5) * 0.36, cmp_[f"{col}_{d}"], 0.33, color=dev_c[d],
                              label=d.upper())
                ax.bar_label(bars, fmt="%.2f" if col == "wh_per_epoch" else "%.0f", fontsize=8, padding=2)
        for ax, t in zip(axes, ("Time per epoch (s)", "Energy per epoch (Wh)")):
            ax.set_xticks(x, [LABEL[m] for m in cmp_.index])
            ax.set_title(t)
        axes[0].legend(loc="upper left")
        save(fig, "fig_cpu_vs_gpu")

    # Energy needed to reach a fixed validation-accuracy target (the MLP may never reach it)
    rows = []
    for run, g in e.groupby("run"):
        g = g.sort_values("epoch").copy()
        g["cum_wh"] = g["energy_kwh"].cumsum() * 1000
        for target in (0.50, 0.65, 0.75):
            hit = g[g["val_accuracy"] >= target]
            rows.append({"model": run, "target_val_acc": target,
                         "epoch": int(hit["epoch"].iloc[0]) if len(hit) else np.nan,
                         "energy_wh": float(hit["cum_wh"].iloc[0]) if len(hit) else np.nan})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "table_energy_to_target.csv", index=False)

    # Simulated early stopping (patience on val_loss) replayed on the logged epochs
    es = []
    for run, g in e.groupby("run"):
        g = g.sort_values("epoch").reset_index(drop=True)
        total = g["energy_kwh"].sum() * 1000
        for patience in (2, 3, 5):
            best, wait, stop = np.inf, 0, len(g)
            for i, v in enumerate(g["val_loss"]):
                if v < best - 1e-4:
                    best, wait = v, 0
                else:
                    wait += 1
                    if wait >= patience:
                        stop = i + 1
                        break
            used = g["energy_kwh"].iloc[:stop].sum() * 1000
            best_idx = g["val_loss"].iloc[:stop].idxmin()          # restore_best_weights
            es.append({"model": run, "patience": patience, "stop_epoch": stop,
                       "energy_wh": used, "energy_saved_pct": 100 * (1 - used / total),
                       "val_acc_restored": g.loc[best_idx, "val_accuracy"],
                       "val_acc_full": g["val_accuracy"].iloc[-1]})
    pd.DataFrame(es).to_csv(RESULTS_DIR / "table_early_stopping.csv", index=False)

    # Region scenarios: same measured energy, different electricity grids
    ci = carbon_intensities()
    reg = ci.assign(key=1).merge(s[["model", "train_energy_kwh"]].assign(key=1), on="key").drop(columns="key")
    reg["co2_g"] = reg["train_energy_kwh"] * reg["g_per_kwh"]
    reg.pivot(index=["country", "g_per_kwh"], columns="model", values="co2_g") \
       .sort_index(level=1).to_csv(RESULTS_DIR / "table_region_scenarios.csv")

    # ---------- figures
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for run, g in e.groupby("run"):
        axes[0].plot(g["epoch"], g["accuracy"], color=C[run], lw=2, ls="--", alpha=0.6)
        axes[0].plot(g["epoch"], g["val_accuracy"], color=C[run], lw=2, label=LABEL[run])
        axes[1].plot(g["epoch"], g["loss"], color=C[run], lw=2, ls="--", alpha=0.6)
        axes[1].plot(g["epoch"], g["val_loss"], color=C[run], lw=2, label=LABEL[run])
    axes[0].set(title="Accuracy (solid = validation, dashed = training)", xlabel="Epoch", ylabel="Accuracy")
    axes[1].set(title="Loss (solid = validation, dashed = training)", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[0].legend(loc="lower right")
    save(fig, "fig_training_curves")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for run, g in e.groupby("run"):
        g = g.sort_values("epoch")
        ax.plot(g["energy_kwh"].cumsum() * 1000, g["val_accuracy"], color=C[run], lw=2,
                marker="o", ms=4, label=LABEL[run])
    ax.set(title="Validation accuracy vs cumulative training energy",
           xlabel="Cumulative energy (Wh)", ylabel="Validation accuracy")
    ax.legend(loc="lower right")
    save(fig, "fig_accuracy_vs_energy")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    order = s.sort_values("energy_wh")
    for ax, col, title in zip(axes, ["energy_wh", "co2_g", "acc_per_wh"],
                              ["Training energy (Wh)", f"Training CO2e (g, grid {COUNTRY_ISO})",
                               "Accuracy points per Wh"]):
        bars = ax.bar([LABEL[m].replace(" ", "\n", 1) for m in order["model"]], order[col],
                      color=[C[m] for m in order["model"]], width=0.6)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, color=TEXT, padding=2)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=9)
    save(fig, "fig_training_footprint")

    piv = reg.pivot(index="country", columns="model", values="co2_g")
    piv = piv.loc[ci.sort_values("g_per_kwh")["country"]]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    y = np.arange(len(piv))
    h = 0.27
    for i, m in enumerate([m for m in C if m in piv.columns]):
        ax.barh(y + (i - 1) * h, piv[m], height=h - 0.03, color=C[m], label=LABEL[m])
    ax.set_yticks(y, piv.index)
    ax.set(title="Same training run, different electricity grids", xlabel="Training emissions (g CO2e)")
    ax.legend(loc="lower right")
    save(fig, "fig_region_scenarios")

    # confusion matrix of the best model
    from data import load_cifar10
    y_te = load_cifar10()[2][1]
    best = s.sort_values("test_acc").iloc[-1]["model"]
    pred = np.load(RESULTS_DIR / f"predictions_{best}_{primary}.npy")
    cm = pd.crosstab(pd.Series(y_te, name="true"), pd.Series(pred, name="pred")).values
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set(xlabel="Predicted class", ylabel="True class",
           title=f"Confusion matrix - {LABEL[best]} (test set)")
    save(fig, "fig_confusion_matrix")
    per_class = pd.DataFrame({"class": CLASS_NAMES, "recall": np.diag(cmn)})
    per_class.to_csv(RESULTS_DIR / "table_per_class_recall.csv", index=False)
    return s


# ----------------------------------------------------------------------------- Module B
def pareto(df, x, y):
    """Rows not dominated (lower x AND higher y)."""
    pts = df.sort_values([x, y], ascending=[True, False])
    keep, best = [], -np.inf
    for i, r in pts.iterrows():
        if r[y] > best:
            keep.append(i)
            best = r[y]
    return df.index.isin(keep)


def module_b():
    p = pd.read_csv(RESULTS_DIR / "module_b_pruning.csv")
    v = pd.read_csv(RESULTS_DIR / "module_b_variants.csv")

    base_ref = v[(v["quant"] == "none") & (v["sparsity"] == 0)].set_index("base_model")
    v["acc_drop_pts"] = 100 * (v["base_model"].map(base_ref["test_acc"]) - v["test_acc"])
    v["compression_x"] = v["base_model"].map(base_ref["size_mb"]) / v["size_mb"]
    v["energy_saving_pct"] = 100 * (1 - v["energy_wh_per_1k"] / v["base_model"].map(base_ref["energy_wh_per_1k"]))
    v["acc_per_mwh"] = v["test_acc"] * 100 / (v["energy_wh_per_1k"])   # acc pts per Wh / 1k imgs
    v["pareto_energy"] = pareto(v, "energy_wh_per_1k", "test_acc")
    v["pareto_size"] = pareto(v, "size_mb", "test_acc")

    # Annual serving footprint if a variant answers 1 million requests per day
    v["annual_kwh_1m_per_day"] = v["energy_wh_per_1k"] * 1000 * 365 / 1000
    v["annual_kg_co2_1m_per_day"] = v["annual_kwh_1m_per_day"] * grid_kg_per_kwh()
    v.to_csv(RESULTS_DIR / "table_module_b_variants.csv", index=False)
    # gzip sizes of the float32 weights (no optimizer state) and of the int8 TFLite file
    kw = v[v["quant"] == "none"].set_index("variant")["gzip_size_mb"]
    i8 = v[v["quant"] == "int8"].set_index("variant")["gzip_size_mb"]
    p["weights_gzip_mb"] = p["variant"].map(lambda t: kw.get(f"{t} | keras-fp32"))
    p["int8_gzip_mb"] = p["variant"].map(lambda t: i8.get(f"{t} | tflite-int8"))
    p = p.drop(columns=["gzip_size_mb"])
    p.to_csv(RESULTS_DIR / "table_module_b_pruning.csv", index=False)

    # ---------- figures
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, g in p.groupby("model"):
        base = base_ref.loc[m]
        xs = [0] + list(g["target_sparsity"] * 100)
        axes[0].plot(xs, [base["test_acc"]] + list(g["test_acc"]), color=C[m], lw=2, marker="o",
                     ms=6, label=LABEL[m])
        axes[1].plot(xs, [base["gzip_size_mb"]] + list(g["weights_gzip_mb"]), color=C[m], lw=2,
                     marker="o", ms=6, label=f"{LABEL[m]} fp32")
        base_i8 = i8.get(f"{m} | tflite-int8")
        axes[1].plot(xs, [base_i8] + list(g["int8_gzip_mb"]), color=C[m], lw=2, ls="--",
                     marker="s", ms=5, label=f"{LABEL[m]} int8")
    axes[0].set(title="Test accuracy after pruning + fine-tune", xlabel="Weight sparsity (%)", ylabel="Test accuracy")
    axes[1].set(title="Compressed (gzip) model size", xlabel="Weight sparsity (%)", ylabel="Size (MB)")
    axes[0].legend(loc="lower left")
    axes[1].legend(loc="upper right", fontsize=8)
    save(fig, "fig_pruning")

    tl = v[(v["format"] == "tflite") & (v["sparsity"] == 0)]
    modes = ["fp32", "dynamic", "fp16", "int8"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    w = 0.26
    models_present = [m for m in C if m in tl["base_model"].unique()]
    for i, m in enumerate(models_present):
        g = tl[tl["base_model"] == m].set_index("quant").reindex(modes)
        x = np.arange(len(modes)) + (i - (len(models_present) - 1) / 2) * w
        axes[0].bar(x, g["size_mb"], w - 0.03, color=C[m], label=LABEL[m])
        axes[1].bar(x, g["test_acc"], w - 0.03, color=C[m])
        axes[2].bar(x, g["energy_wh_per_1k"] * 1000, w - 0.03, color=C[m])
    for ax, t, yl in zip(axes, ["Model size", "Test accuracy", "Inference energy"],
                         ["MB", "Accuracy", "mWh per 1,000 images"]):
        ax.set_xticks(np.arange(len(modes)), modes)
        ax.set(title=t, ylabel=yl, xlabel="Post-training quantization")
    axes[1].set_ylim(0, 1)
    axes[0].legend(loc="upper right")
    save(fig, "fig_quantization")

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for m in models_present:
        g = v[v["base_model"] == m]
        ax.scatter(g["energy_wh_per_1k"] * 1000, g["test_acc"], s=36, color=C[m], label=LABEL[m],
                   edgecolor="white", linewidth=1.5, zorder=3)
    front = v[v["pareto_energy"]].sort_values("energy_wh_per_1k")
    ax.plot(front["energy_wh_per_1k"] * 1000, front["test_acc"], color=GRAY, lw=1.2, ls="--",
            zorder=2, label="Pareto front")
    ax.set_xscale("log")
    ax.set(title="Accuracy vs inference energy for every variant",
           xlabel="Inference energy (mWh per 1,000 images, log scale)", ylabel="Test accuracy")
    ax.legend(loc="lower right")
    save(fig, "fig_pareto")
    return v, p


def export_app_assets():
    """Grid intensities and a few test images for the demo app."""
    carbon_intensities().to_csv(RESULTS_DIR / "grid_intensity.csv", index=False)
    from PIL import Image
    from data import load_cifar10
    from config import ROOT
    x_te, y_te = load_cifar10()[2]
    out = ROOT / "samples"
    out.mkdir(exist_ok=True)
    for c, name in enumerate(CLASS_NAMES):
        for k, i in enumerate(np.where(y_te == c)[0][:3]):
            Image.fromarray((x_te[i] * 255).astype(np.uint8)).save(out / f"{c:02d}_{name}_{k + 1}.png")

    # example grid for the report: 6 images per class
    fig, axes = plt.subplots(6, 10, figsize=(10, 6.4))
    for c, name in enumerate(CLASS_NAMES):
        idx = np.where(y_te == c)[0][:6]
        for r, i in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(x_te[i])
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[0, c].set_title(name, fontsize=9)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    save(fig, "fig_dataset_examples")


if __name__ == "__main__":
    export_app_assets()
    a = module_a()
    print(a[["model", "params", "macs_m", "test_acc", "energy_wh", "co2_g", "acc_per_wh"]].to_string(index=False))
    if (RESULTS_DIR / "module_b_variants.csv").exists():
        v, p = module_b()
        print(p.to_string(index=False))
        print(v[["variant", "test_acc", "size_mb", "latency_ms_per_img", "energy_wh_per_1k",
                 "pareto_energy"]].to_string(index=False))
