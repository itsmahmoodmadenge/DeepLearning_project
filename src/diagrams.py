"""Draw the architecture and pipeline diagrams used in the report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from config import FIGURES_DIR

TEXT, EDGE = "#191919", "#9c9c9c"
FILL = {"in": "#eef0f2", "aug": "#e9e4fb", "conv": "#dcebfb", "pool": "#fde6da",
        "dense": "#d6f3ec", "out": "#fdf0cc", "step": "#dcebfb"}


def box(ax, x, y, w, h, text, kind, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=FILL[kind], ec=EDGE, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=TEXT)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=0.9))


def chain(name, title, blocks, width=13):
    fig, ax = plt.subplots(figsize=(width, 2.3))
    n = len(blocks)
    w, gap = (width - 0.4 - (n - 1) * 0.25) / n, 0.25
    x = 0.2
    for i, (text, kind) in enumerate(blocks):
        box(ax, x, 0.35, w, 1.3, text, kind, fs=7.5)
        if i < n - 1:
            arrow(ax, x + w, 1.0, x + w + gap, 1.0)
        x += w + gap
    ax.set_xlim(0, width)
    ax.set_ylim(0, 2.1)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.axis("off")
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    chain("fig_arch_baseline_cnn", "VGG-style CNN (baseline_cnn) - 551,914 parameters", [
        ("Input\n32x32x3", "in"),
        ("Augment\nflip + shift", "aug"),
        ("Block 1\n2x[Conv3x3-32\nBN, ReLU]\nMaxPool, Drop .2", "conv"),
        ("Block 2\n2x[Conv3x3-64\nBN, ReLU]\nMaxPool, Drop .3", "conv"),
        ("Block 3\n2x[Conv3x3-128\nBN, ReLU]\nMaxPool, Drop .4", "conv"),
        ("Flatten\n4x4x128\n= 2048", "pool"),
        ("Dense 128\nReLU\nDropout .5", "dense"),
        ("Dense 10\nSoftmax", "out"),
    ])
    chain("fig_arch_light_cnn", "Lightweight depthwise-separable CNN (light_cnn) - 144,906 parameters", [
        ("Input\n32x32x3", "in"),
        ("Augment\nflip + shift", "aug"),
        ("Conv3x3-32\nBN, ReLU6", "conv"),
        ("DS block x2\n64 ch\n(stride 1, 2)", "conv"),
        ("DS block x2\n128 ch\n(stride 1, 2)", "conv"),
        ("DS block x2\n256 ch\n(stride 1, 2)", "conv"),
        ("Global\nAvgPool", "pool"),
        ("Dropout .3\nDense 10\nSoftmax", "out"),
    ])
    chain("fig_arch_mlp", "Multilayer perceptron (mlp) - 1,707,274 parameters", [
        ("Input\n32x32x3", "in"), ("Flatten\n3072", "pool"), ("Dense 512\nReLU\nDropout .3", "dense"),
        ("Dense 256\nReLU\nDropout .3", "dense"), ("Dense 10\nSoftmax", "out"),
    ], width=9)
    chain("fig_pipeline", "Project pipeline", [
        ("CIFAR-10\n45k / 5k / 10k\nsplit", "in"),
        ("Module A\nTrain 3 models\n(TensorFlow/Keras)", "step"),
        ("CodeCarbon\nper-epoch energy\n& CO2e", "aug"),
        ("Module B\nPruning 50-90%\nfine-tune", "step"),
        ("Quantization\nTFLite fp32/dyn/\nfp16/int8", "step"),
        ("Inference\nbenchmark\nacc/size/energy", "aug"),
        ("Pandas analysis\nmetrics, Pareto,\ngrid scenarios", "dense"),
        ("Streamlit app\nprediction +\ndashboard", "out"),
    ])


if __name__ == "__main__":
    main()
