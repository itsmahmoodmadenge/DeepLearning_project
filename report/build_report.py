"""Fill the CSDS4208 project report template with the project content.

python report/build_report.py <template.docx> <output.docx>
"""
import copy
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH

from content import (A, CODE_CALLBACK, CODE_PRUNE, CODE_QUANT, CODE_TRACKER, CPU_GPU, DEPLOY, ES, FIG,
                     LECTURER, NAMES, P, RECALL, REFS, REGION, REPO, RES, SUBTITLE, TARGET, TEAM, TITLE,
                     V, variant)
from docx_helpers import Writer, set_par_text


def training_log_figure():
    """Render an excerpt of the real GPU training log as a terminal-style image."""
    lines = [l.rstrip() for l in open(RES / "log_module_a_gpu.txt", encoding="utf-8", errors="ignore")]
    keep = [l for l in lines if l.startswith(("device", "train/val", "===", "  epoch", "-->"))
            or ("704/704" in l)]
    start = next(i for i, l in enumerate(keep) if "baseline_cnn" in l and l.startswith("==="))
    excerpt = keep[start:start + 9] + ["   ..."] + [l for l in keep if l.startswith("-->")]
    fig, ax = plt.subplots(figsize=(10, 0.24 * len(excerpt) + 0.4))
    fig.patch.set_facecolor("#1e1e1e")
    ax.set_facecolor("#1e1e1e"); ax.axis("off")
    for i, l in enumerate(excerpt):
        ax.text(0.005, 1 - (i + 0.5) / len(excerpt), l[:125], family="Consolas", fontsize=8.2,
                color="#9cdcfe" if l.startswith(("===", "-->")) else "#d4d4d4",
                va="center", transform=ax.transAxes)
    fig.savefig(FIG / "screen_training_log.png", dpi=200, bbox_inches="tight", facecolor="#1e1e1e")
    plt.close(fig)


def fill_cover(doc):
    body = list(doc.element.body.iterchildren())
    paras = {i: el for i, el in enumerate(body)}
    from docx.text.paragraph import Paragraph
    P_ = lambda i: Paragraph(paras[i], doc)
    set_par_text(P_(9), TITLE.upper())
    for k, i in enumerate((18, 19, 20)):
        set_par_text(P_(i), f"{TEAM[k][0]} - {TEAM[k][1]}")
    new = copy.deepcopy(paras[20])
    paras[20].addnext(new)
    set_par_text(Paragraph(new, doc), f"{TEAM[3][0]} - {TEAM[3][1]}")
    set_par_text(P_(24), LECTURER)
    set_par_text(P_(27), "Date of Submission: December 2026")
    set_par_text(P_(29), "Academic Year: 2026-2027\t\t\t\t\tSemester: Fall")
    return body


def clear_template_body(doc, body):
    # body[39] page break .. body[132]: template guidance; body[133]: section break (kept);
    # body[134..168]: formatting-rules page (removed). The final sectPr carries page numbers.
    for el in body[39:133] + body[134:169]:
        if el.tag.endswith("}p") or el.tag.endswith("}tbl"):
            el.getparent().remove(el)
    return doc.element.body[-1]           # final sectPr = anchor for new content


def f(x, nd=1):
    return f"{x:.{nd}f}"


def build(template, out):
    training_log_figure()
    doc = Document(template)
    body = fill_cover(doc)
    anchor = clear_template_body(doc, body)
    w = Writer(doc, anchor)

    b, l, m = A.loc["baseline_cnn"], A.loc["light_cnn"], A.loc["mlp"]
    b8 = variant("baseline_cnn | tflite-int8")
    bk = variant("baseline_cnn | keras-fp32")
    p50 = variant("baseline_cnn_pruned50 | tflite-int8")
    l16 = variant("light_cnn | tflite-fp16")
    cg = CPU_GPU

    # ------------------------------------------------------------------ Abstract
    w.heading("Abstract", 1, center=True)
    w.para(
        "Training and running deep learning (DL) models consumes electricity, and on a fossil-heavy grid "
        "that electricity becomes carbon emissions. Most course and research projects report accuracy only, "
        "so the environmental cost of a model stays invisible. This project builds a measurement and "
        "optimisation pipeline that makes that cost visible and then reduces it. In Module A, three "
        "CIFAR-10 image classifiers (a multilayer perceptron, a VGG-style convolutional network and a "
        "lightweight depthwise-separable CNN) were trained with TensorFlow on an NVIDIA GTX 1650 GPU while "
        "CodeCarbon logged CPU, GPU and RAM energy and CO2-equivalent emissions for every epoch. In Module B, "
        "the trained models were compressed with gradual magnitude pruning (50, 75 and 90 % sparsity) and "
        "post-training quantization (float16, dynamic-range and full int8 TensorFlow Lite), and every "
        f"variant was benchmarked for accuracy, size, latency and energy per 1,000 predictions. The VGG-style "
        f"CNN reached {b.test_acc:.1%} test accuracy for {f(b.energy_wh,2)} Wh and {f(b.co2_g,2)} g CO2e on "
        f"the Omani grid. Training on the GPU was {f(cg.loc['baseline_cnn','speedup_x'])} times faster and "
        f"used {f(cg.loc['baseline_cnn','energy_ratio_cpu_over_gpu'])} times less energy per epoch than on the "
        f"CPU. Pruning 50 % of the weights followed by int8 quantization produced a model with {p50.test_acc:.1%} "
        f"accuracy that is {f(p50.gzip_size_mb*1000,0)} KB compressed, {f(bk.gzip_size_mb/p50.gzip_size_mb)} "
        "times smaller than the original. Pandas analysis turned the logs into sustainable-DL metrics such "
        "as accuracy per watt-hour, grams of CO2e per accuracy point, a Pareto front of accuracy against "
        "energy, early-stopping savings and electricity-grid scenarios. A Streamlit application "
        "demonstrates prediction with the compressed models and lets users estimate yearly serving "
        "emissions. The results show that model choice, hardware, compression and where a model runs "
        "change the footprint by large factors while accuracy changes little.", indent=False)
    w.para("**Keywords:** Green AI, energy efficiency, carbon footprint, CodeCarbon, model compression, "
           "pruning, quantization, TensorFlow, sustainable deep learning.", indent=False)
    w.page_break()

    # ------------------------------------------------------------------ Chapter 1
    w.heading("Chapter 1: Introduction", 1)
    w.heading("1.1 Background Information", 2)
    w.para("Deep learning has improved image recognition, language processing and many other tasks, but "
           "the improvements have come with fast growth in computation. Strubell et al. estimated that "
           "training one large NLP model with neural architecture search can emit as much CO2 as several "
           "cars over their lifetime [1], and Schwartz et al. called for \"Green AI\" that reports "
           "efficiency next to accuracy [2]. Patterson et al. showed that the same training job can differ "
           "in emissions by up to two orders of magnitude depending on the hardware, data-centre "
           "efficiency and electricity grid [3]. Tools such as the ML CO2 Impact calculator [4], the "
           "experiment-impact-tracker [5] and CodeCarbon [7] now make it possible to measure these "
           "costs directly during training.")
    w.heading("1.2 Project Objectives", 2)
    w.bullets([
        "Measure the energy (kWh) and carbon emissions (kg CO2e) of training DL models with CodeCarbon, "
        "broken down by CPU, GPU and RAM and by epoch (Module A).",
        "Compare architectures of different size and type (MLP, VGG-style CNN, lightweight CNN) on "
        "accuracy, parameters, operations and energy.",
        "Quantify how the choice of hardware (CPU vs GPU), stopping rule and electricity grid changes "
        "the footprint.",
        "Apply model compression (pruning and quantization) and measure its effect on accuracy, size, "
        "latency and inference energy (Module B).",
        "Define and compute sustainable-DL metrics with Pandas and identify Pareto-optimal models.",
        "Deliver a working demonstration system that predicts with the compressed models and shows the "
        "footprint results.",
    ])
    w.heading("1.3 Significance", 2)
    w.para("The project turns an abstract concern into numbers a developer can act on. It shows students "
           "and practitioners how to report energy and emissions with every model, which choices matter "
           "most, and how to cut the footprint of deployment, where a model may answer millions of "
           "requests. For Oman, whose electricity is about 95 % generated from natural gas and oil with a carbon intensity of "
           "about 544 g CO2e/kWh [7], efficient models translate directly into lower emissions and support "
           "the sustainability goals of Oman Vision 2040.")
    w.heading("1.4 Scope", 2)
    w.para("In scope: image classification on CIFAR-10; three architectures trained from scratch; energy "
           "and emission tracking of training and inference on one desktop machine (Intel Core i5-10400F, "
           "16 GB RAM, NVIDIA GTX 1650 4 GB); unstructured magnitude pruning; post-training quantization "
           "to TensorFlow Lite; analysis in Pandas; a Streamlit demo. Out of scope: large language models, "
           "embodied (manufacturing) emissions of the hardware, water use, distributed or cloud training, "
           "and quantization-aware training.")
    w.heading("1.5 Methodology Overview", 2)
    w.para("Figure 1 shows the pipeline. CIFAR-10 is split into training, validation and test sets. "
           "Module A trains the three models while a CodeCarbon tracker records each epoch. Module B "
           "prunes and fine-tunes the CNNs, converts every model to four TensorFlow Lite formats and "
           "benchmarks all 33 variants. A Pandas analysis script computes the metrics, tables and "
           "figures, and a Streamlit app presents the system.")
    w.figure(FIG / "fig_pipeline.png", "Project pipeline from data to deployment")

    # ------------------------------------------------------------------ Chapter 2
    w.page_break()
    w.heading("Chapter 2: Problem Identification and Analysis", 1)
    w.heading("2.1 Description of the Problem", 2)
    w.para("DL practitioners select models by accuracy and rarely measure the energy those models consume "
           "in training and in use. Without measurement there is no way to compare the environmental cost "
           "of design choices, and models are often larger, trained longer and deployed in heavier formats "
           "than necessary. The problem addressed here is the lack of a simple, repeatable method to "
           "measure the footprint of DL training and inference and to reduce it while keeping accuracy.")
    w.heading("2.2 Evidence of the Problem", 2)
    w.para("Published studies document the scale of the issue. Training BERT-base on GPUs was estimated "
           "at about 652 kg CO2e, comparable to a trans-American flight for one passenger [1]. Training "
           "BLOOM (176 billion parameters) emitted about 25 t CO2e from dynamic power alone, rising to "
           "about 50 t when equipment manufacturing and idle consumption were included [6]. Henderson et "
           "al. found that very few papers reported energy or carbon, and proposed systematic reporting "
           "[5]. Our own measurements (Chapter 4) show the same effects on a small scale: on identical "
           "data, the most energy-hungry choice used up to "
           f"{f(cg.loc['baseline_cnn','energy_ratio_cpu_over_gpu'])} times more energy per epoch than the "
           "most efficient one.")
    w.heading("2.3 Stakeholders", 2)
    w.bullets([
        "**ML engineers and students** who choose architectures, hardware and training settings.",
        "**Organisations and universities** that pay for the electricity and report on sustainability.",
        "**Cloud and data-centre operators** whose capacity and grid contracts determine emissions.",
        "**End users and device makers** who run models on phones and edge devices with limited battery.",
        "**Society and policymakers**, who bear the climate cost and set national targets such as Oman "
        "Vision 2040.",
    ])
    w.heading("2.4 Supporting Data/Research", 2)
    w.para("Research on efficient models supports the solution. Deep Compression combined pruning, "
           "quantization and Huffman coding to shrink AlexNet and VGG-16 by 35 to 49 times without loss of "
           "accuracy [8]. Zhu and Gupta showed that gradual pruning of a large sparse model beats training "
           "a small dense model of the same size [9]. Integer-only quantization allows 8-bit inference "
           "with small accuracy loss [10], and depthwise-separable convolutions reduce operations by 8 to "
           "9 times in MobileNets [13]. The Software Carbon Intensity specification (ISO/IEC 21031:2024) "
           "gives a standard way to express emissions per functional unit, such as per prediction [18].")

    # ------------------------------------------------------------------ Chapter 3
    w.page_break()
    w.heading("Chapter 3: Solution Design and Implementation", 1)
    w.heading("3.1 Development and Design Process", 2)
    w.para("The work followed an iterative, experiment-driven process: (1) requirements from the "
           "project guideline and rubric; (2) environment set-up and a one-epoch smoke test of every "
           "script; (3) Module A training with tracking; (4) Module B compression and benchmarking; "
           "(5) analysis and visualisation; (6) the demo application; (7) documentation. All random seeds "
           "were fixed (seed 42) and every result is written to CSV so the analysis can be re-run.")
    w.heading("3.2 Tools and Technologies Used", 2)
    w.table(["Tool", "Version", "Purpose"], [
        ["Python", "3.10", "Programming language"],
        ["TensorFlow / Keras", "2.10.1 (GPU), 2.21 (CPU)", "Model building, training, TFLite conversion"],
        ["CUDA / cuDNN", "11.8 / 8.9", "GPU acceleration on the GTX 1650"],
        ["CodeCarbon", "3.3.3", "Energy and CO2e tracking (CPU, GPU via NVML, RAM)"],
        ["TensorFlow Lite", "built-in", "Post-training quantization and inference"],
        ["Pandas / NumPy", "2.2 / 1.26", "Analysis of energy logs, metrics, scenarios"],
        ["Matplotlib", "3.10", "Figures"],
        ["Streamlit", "1.57", "Demonstration web application"],
        ["Git / GitHub", "2.53", "Version control and code hosting"],
    ], "Tools and technologies", col_widths=[1.6, 1.9, 3.0])
    w.heading("3.3 Solution Overview", 2)
    w.para("The solution has four parts. **Module A** (module_a_train.py) builds each model, attaches an "
           "OfflineEmissionsTracker and a Keras callback that opens a CodeCarbon task at the start of "
           "every epoch and closes it at the end, so each epoch gets its own energy and CO2e record next to "
           "its loss and accuracy. **Module B** (module_b_optimize.py) loads the trained CNNs, applies "
           "gradual magnitude pruning with a four-epoch fine-tune whose energy is also tracked, converts "
           "every model to TensorFlow Lite in four precisions and measures accuracy, size, latency and "
           "energy of three passes over the 10,000 test images. **Analysis** (analysis.py) joins the "
           "CSV logs in Pandas and computes the metrics in Table 2. The **Streamlit app** (app.py) runs "
           "the TFLite models and displays the results.")
    w.table(["Metric", "Definition", "Purpose"], [
        ["Energy (Wh)", "CPU + GPU + RAM energy measured by CodeCarbon", "Raw resource use"],
        ["Emissions (g CO2e)", "Energy x grid carbon intensity (Oman 544 g/kWh)", "Climate impact"],
        ["Accuracy per Wh", "Test accuracy (%) / training energy (Wh)", "Efficiency of learning"],
        ["g CO2e per accuracy point", "Training emissions / test accuracy (%)", "Carbon cost of quality"],
        ["Energy per 1,000 predictions", "Inference energy / images x 1,000", "Deployment cost (SCI-style)"],
        ["Compression ratio", "Original size / compressed size", "Storage and transfer saving"],
        ["Pareto optimality", "No other variant is both more accurate and cheaper", "Model selection"],
    ], "Sustainable deep learning metrics computed in the analysis", col_widths=[1.7, 2.9, 1.9])
    w.heading("3.4 Solution Justification", 2)
    w.para("The design follows recognised standards and practices. Emissions are reported as CO2-equivalent "
           "using location-based grid intensity, as in the GHG Protocol and CodeCarbon methodology [7]. "
           "Inference cost is expressed per functional unit (per 1,000 predictions), following the "
           "Software Carbon Intensity specification ISO/IEC 21031:2024 [18]. CodeCarbon runs offline with "
           "a fixed country code so no personal data (IP address) is sent to a geolocation service. "
           "TensorFlow Lite is an open, documented format used on billions of mobile devices, so the "
           "compressed models can be deployed as they are. Fixed seeds, saved logs and a public "
           "repository make the results reproducible, which Henderson et al. identify as the main gap "
           "in energy reporting [5].")
    w.heading("3.5 Dataset Description", 2)
    w.table(["Property", "Value"], [
        ["Dataset name", "CIFAR-10"],
        ["Source", "Krizhevsky (2009), University of Toronto [11]; loaded through Keras"],
        ["Number of samples", "60,000 colour images (50,000 train + 10,000 test)"],
        ["Split used", "45,000 training / 5,000 validation (random, seed 42) / 10,000 test"],
        ["Image size / features", "32 x 32 pixels x 3 RGB channels = 3,072 values, scaled to [0, 1]"],
        ["Classes (10, balanced)", "airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck"],
        ["Augmentation (CNNs)", "Random horizontal flip and random shift of up to 4 pixels"],
    ], "CIFAR-10 dataset summary", col_widths=[1.9, 4.6])
    w.figure(FIG / "fig_dataset_examples.png", "Example CIFAR-10 test images, six per class", width=5.8)

    w.heading("3.6 Model Architecture", 2)
    w.para("**Type of deep learning model.** Two convolutional neural networks (CNNs) and one multilayer "
           "perceptron (MLP) were built. CNNs were selected because convolution shares weights across the "
           "image and captures local patterns such as edges and textures, which suits image "
           "classification. The VGG-style CNN [12] is the accuracy baseline. The Light DS-CNN follows "
           "MobileNet [13] and uses depthwise-separable convolutions to cut parameters and operations. "
           "The MLP, which ignores spatial structure, is included to show that more parameters do not "
           "mean better accuracy or a larger footprint.")
    w.para("**Layers used.** *Conv2D* layers (3 x 3 kernels) learn spatial features; *BatchNormalization* "
           "[14] normalises activations to stabilise and speed up training; *MaxPooling2D* halves the "
           "spatial size; *Dropout* [15] (rates 0.2 to 0.5) reduces overfitting; *DepthwiseConv2D* followed "
           "by a 1 x 1 Conv2D forms a depthwise-separable block; *GlobalAveragePooling2D* and *Flatten* "
           "turn feature maps into a vector; *Dense* layers perform the final classification.")
    w.para("**Activation functions.** ReLU, f(x) = max(0, x), is used in the hidden layers because it is "
           "cheap and avoids vanishing gradients. The Light DS-CNN uses ReLU6 (ReLU capped at 6), which is "
           "robust to low-precision quantization. The output layer uses softmax to give a probability for "
           "each of the 10 classes.")
    w.para("**Loss function.** Sparse categorical cross-entropy, L = -log p(y), where p(y) is the "
           "predicted probability of the true class. It is the standard loss for multi-class "
           "classification with integer labels.")
    w.para("**Optimizer.** Adam [16] with learning rate 0.001 (0.0001 during pruning fine-tune). Adam "
           "adapts the step size of each weight from running averages of the gradient and its square, "
           "which converges quickly without manual tuning.")
    w.table(["Model", "Parameters", "MACs / image", "Key layers"], [
        ["MLP", f"{int(m.params):,}", f"{f(m.macs_m,2)} M", "Flatten, Dense 512-256-10, Dropout 0.3"],
        ["VGG-style CNN", f"{int(b.params):,}", f"{f(b.macs_m,1)} M",
         "3 blocks of 2 x (Conv3x3, BN, ReLU) + MaxPool + Dropout; Dense 128; Dense 10"],
        ["Light DS-CNN", f"{int(l.params):,}", f"{f(l.macs_m,1)} M",
         "Conv3x3-32; 6 depthwise-separable blocks (64-256 ch); GAP; Dense 10"],
    ], "Model architectures (MACs = multiply-accumulate operations)", col_widths=[1.3, 1.0, 1.1, 3.1])
    w.figure(FIG / "fig_arch_baseline_cnn.png", "Architecture of the VGG-style CNN (baseline_cnn)")
    w.figure(FIG / "fig_arch_light_cnn.png", "Architecture of the lightweight depthwise-separable CNN (light_cnn)")
    w.figure(FIG / "fig_arch_mlp.png", "Architecture of the multilayer perceptron (mlp)", width=4.8)

    w.heading("3.7 Model Training", 2)
    w.para("All three models were trained with the same settings (Table 5) on the GPU. Every epoch was "
           "tracked by CodeCarbon, which samples CPU power from the processor's TDP and load, GPU power "
           "from the NVIDIA driver (NVML) and RAM power from installed memory every two seconds. The same "
           "models were also trained for three epochs on the CPU only, to compare hardware.")
    w.table(["Parameter", "Value"], [
        ["Training dataset size", "45,000 images"],
        ["Validation dataset size", "5,000 images"],
        ["Test dataset size", "10,000 images"],
        ["Epochs", "30 (Module A); 4 fine-tune epochs per pruning level (Module B)"],
        ["Batch size", "64"],
        ["Learning rate", "0.001 (Adam); 0.0001 for pruning fine-tune"],
        ["Optimizer / loss", "Adam / sparse categorical cross-entropy"],
        ["Hardware", "NVIDIA GeForce GTX 1650 (4 GB) GPU; Intel Core i5-10400F CPU; 16 GB RAM"],
        ["Software", "TensorFlow 2.10.1, CUDA 11.8, cuDNN 8.9, Windows 11"],
        ["Energy tracking", "CodeCarbon 3.3.3, offline mode, Oman grid (544.47 g CO2e/kWh)"],
    ], "Training configuration", col_widths=[2.0, 4.5])

    # ------------------------------------------------------------------ Chapter 4
    w.page_break()
    w.heading("Chapter 4: Results and Recommendations", 1)
    w.heading("4.1 Model Evaluation", 2)
    w.para(f"Table 6 summarises Module A. The VGG-style CNN achieved the best test accuracy, "
           f"{b.test_acc:.2%} with test loss {f(b.test_loss,3)}, followed by the Light DS-CNN at "
           f"{l.test_acc:.2%}. The MLP reached only {m.test_acc:.2%} even though it has three times more "
           "parameters than the VGG-style CNN, because fully connected layers cannot exploit the spatial "
           "structure of images.")
    rows = []
    for k in ("mlp", "baseline_cnn", "light_cnn"):
        r = A.loc[k]
        rows.append([NAMES[k], f"{r.test_acc:.2%}", f(r.test_loss, 3), f(r.train_time_s / 60, 1),
                     f(r.energy_wh, 2), f(r.co2_g, 2), f(r.acc_per_wh, 1), f(r.g_co2_per_acc_pt, 3)])
    w.table(["Model", "Test acc.", "Test loss", "Time (min)", "Energy (Wh)", "CO2e (g)", "Acc. pts / Wh",
             "g CO2e / acc. pt"], rows, "Module A results: accuracy and training footprint (30 epochs, GPU)",
            col_widths=[1.2, 0.75, 0.7, 0.75, 0.8, 0.75, 0.8, 0.85], size=9)
    w.figure(FIG / "fig_training_curves.png", "Training vs validation accuracy and loss for the three models")
    w.para("The training curves (Figure 6) show that both CNNs generalise well: validation accuracy tracks "
           "training accuracy because of augmentation, batch normalisation and dropout. The MLP plateaus "
           "near 42 %. Figure 7 gives the confusion matrix of the VGG-style CNN. Vehicles are recognised "
           f"best (ship {RECALL.set_index('class').loc['ship','recall']:.0%}, automobile "
           f"{RECALL.set_index('class').loc['automobile','recall']:.0%} recall), while cat "
           f"({RECALL.set_index('class').loc['cat','recall']:.0%}) and dog "
           f"({RECALL.set_index('class').loc['dog','recall']:.0%}) are confused with each other most, "
           "since they share shape and texture at 32 x 32 pixels.")
    w.figure(FIG / "fig_confusion_matrix.png", "Confusion matrix of the VGG-style CNN on the 10,000 test images", width=4.6)

    w.heading("4.2 Energy and Carbon Footprint of Training (Module A)", 2)
    w.para(f"Training all three models used {f(A.energy_wh.sum(),1)} Wh and emitted {f(A.co2_g.sum(),1)} g "
           f"CO2e. The GPU drew most of the energy ({b.gpu_energy_kwh / b.train_energy_kwh:.0%} for the "
           f"VGG-style CNN), followed by the CPU ({b.cpu_energy_kwh / b.train_energy_kwh:.0%}) and RAM "
           f"({b.ram_energy_kwh / b.train_energy_kwh:.0%}); the machine averaged about "
           f"{f(b.avg_power_w,0)} W while training. A key finding is that fewer operations did not mean "
           f"less energy: the Light DS-CNN needs {f(b.macs_m / l.macs_m,1)} times fewer MACs than the "
           f"VGG-style CNN, yet it used {f(l.energy_wh / b.energy_wh,2)} times more energy, because "
           "depthwise convolutions are memory-bound and poorly optimised on GPUs, so each epoch took "
           f"longer ({f(l.s_per_epoch,1)} s vs {f(b.s_per_epoch,1)} s). FLOPs and parameter counts are "
           "therefore not reliable proxies for energy; it has to be measured.")
    w.figure(FIG / "fig_training_footprint.png", "Training energy, emissions and accuracy per Wh of each model")
    w.figure(FIG / "fig_accuracy_vs_energy.png", "Validation accuracy against cumulative training energy", width=5.2)
    t = TARGET.set_index(["model", "target_val_acc"])
    w.para("Figure 9 shows diminishing returns. The VGG-style CNN reached 75 % validation accuracy after "
           f"{int(t.loc[('baseline_cnn',0.75),'epoch'])} epochs and {f(t.loc[('baseline_cnn',0.75),'energy_wh'],2)} Wh, "
           f"{t.loc[('baseline_cnn',0.75),'energy_wh'] / b.energy_wh:.0%} of the full budget; the remaining "
           f"{30 - int(t.loc[('baseline_cnn',0.75),'epoch'])} epochs bought about ten more accuracy points.")
    w.heading("4.3 Hardware and Stopping Strategy", 2)
    rows = []
    for k in ("mlp", "baseline_cnn", "light_cnn"):
        r = cg.loc[k]
        rows.append([NAMES[k], f(r.s_per_epoch_cpu, 1), f(r.s_per_epoch_gpu, 1), f(r.wh_per_epoch_cpu, 3),
                     f(r.wh_per_epoch_gpu, 3), f(r.speedup_x, 1) + "x", f(r.energy_ratio_cpu_over_gpu, 1) + "x"])
    w.table(["Model", "CPU s/epoch", "GPU s/epoch", "CPU Wh/epoch", "GPU Wh/epoch", "Speed-up",
             "Energy saving"], rows, "CPU (i5-10400F) vs GPU (GTX 1650) training per epoch",
            col_widths=[1.3, 0.85, 0.85, 0.95, 0.95, 0.8, 0.9], size=9)
    w.para("The GPU draws more power than the CPU (about 90 W vs 48 W for the whole machine) but finishes "
           f"{f(cg.loc['baseline_cnn','speedup_x'],1)} times sooner, so each epoch of the VGG-style CNN used "
           f"{f(cg.loc['baseline_cnn','energy_ratio_cpu_over_gpu'],1)} times less energy. Energy is power "
           "multiplied by time, and for parallel workloads the time saving dominates.")
    es = ES.set_index(["model", "patience"])
    w.para("Early stopping was evaluated by replaying the logged validation losses. With patience 3, "
           f"training of the VGG-style CNN would have stopped at epoch {int(es.loc[('baseline_cnn',3),'stop_epoch'])}, "
           f"saving {f(es.loc[('baseline_cnn',3),'energy_saved_pct'],0)} % of the energy but losing "
           f"{100*(es.loc[('baseline_cnn',3),'val_acc_full'] - es.loc[('baseline_cnn',3),'val_acc_restored']):.0f} "
           "accuracy points, because augmented training makes the validation loss noisy. With patience 5 "
           "it never triggered. For the MLP, which had plateaued, patience 3 saved "
           f"{f(es.loc[('mlp',3),'energy_saved_pct'],0)} % with no loss. Early stopping saves energy only "
           "when it is tuned to the noise of the validation curve.")
    w.heading("4.4 Where the Model Is Trained", 2)
    reg = REGION.set_index("country")
    w.para("Because emissions are energy multiplied by grid carbon intensity, the same measured energy "
           "gives very different footprints in different countries (Figure 10). Training the VGG-style "
           f"CNN would emit {f(reg.loc['Norway','baseline_cnn'],2)} g CO2e in Norway (28 g/kWh), "
           f"{f(reg.loc['Oman','baseline_cnn'],2)} g in Oman and {f(reg.loc['South Africa','baseline_cnn'],2)} g "
           f"in South Africa, a factor of {f(reg.loc['South Africa','baseline_cnn']/reg.loc['Norway','baseline_cnn'],0)}. "
           "Choosing a low-carbon region or a time of day with more solar power is often the single largest "
           "reduction available, consistent with Patterson et al. [3].")
    w.figure(FIG / "fig_region_scenarios.png", "Emissions of the same training runs on different electricity grids", width=5.4)

    w.heading("4.5 Optimisation Strategies (Module B)", 2)
    w.para("**Pruning.** Table 8 and Figure 11 show gradual magnitude pruning. At 50 % sparsity both CNNs "
           f"became more accurate (VGG-style {P.iloc[0].test_acc:.2%}, Light {P.iloc[3].test_acc:.2%}) because "
           "the fine-tune at a low learning rate also acted as extra training. The VGG-style CNN kept "
           f"{P.iloc[1].test_acc:.1%} at 75 % sparsity and dropped to {P.iloc[2].test_acc:.1%} at 90 %. The "
           "already compact Light DS-CNN had little redundancy: it fell to "
           f"{P.iloc[4].test_acc:.1%} at 75 % and {P.iloc[5].test_acc:.1%} at 90 %. Each pruning fine-tune "
           f"cost about {f(P.iloc[0].finetune_energy_kwh*1000,1)} Wh, {P.iloc[0].finetune_energy_kwh*1000/b.energy_wh:.0%} "
           "of the original training energy.")
    rows = []
    for _, r in P.iterrows():
        rows.append([NAMES[r.model], f"{r.target_sparsity:.0%}", f"{r.actual_sparsity:.1%}", f"{r.test_acc:.2%}",
                     f(r.finetune_energy_kwh * 1000, 2), f(r.weights_gzip_mb * 1000, 0), f(r.int8_gzip_mb * 1000, 0)])
    w.table(["Model", "Target", "Actual sparsity", "Test acc.", "Fine-tune Wh", "fp32 gzip KB", "int8 gzip KB"],
            rows, "Pruning results (4-epoch fine-tune with the Zhu-Gupta schedule)",
            col_widths=[1.3, 0.7, 0.9, 0.8, 0.9, 0.9, 0.9], size=9)
    w.figure(FIG / "fig_pruning.png", "Accuracy and compressed size against weight sparsity")
    w.para("**Quantization.** Post-training quantization (Figure 12) cut model size by 2 times (float16) "
           f"and about 4 times (dynamic-range and int8) with almost no loss: the int8 VGG-style CNN scored "
           f"{b8.test_acc:.2%} against {bk.test_acc:.2%} in float32. On the desktop CPU, inference energy did "
           "not fall with int8, because the float32 kernels in TensorFlow Lite and oneDNN are already "
           "highly optimised for x86 and the int8 path adds quantize/dequantize steps; the energy benefit of "
           "int8 appears on mobile and edge hardware with integer accelerators [10]. The fp16 Light DS-CNN "
           f"was the most energy-efficient CNN at {f(l16.energy_wh_per_1k*1000,2)} mWh per 1,000 images.")
    w.figure(FIG / "fig_quantization.png", "Size, accuracy and inference energy of each quantization mode")
    front = V[V.pareto_energy].sort_values("energy_wh_per_1k")
    rows = [[r.variant.replace(" | ", " / "), f"{r.test_acc:.2%}", f(r.size_mb * 1000, 0), f(r.gzip_size_mb * 1000, 0),
             f(r.latency_ms_per_img, 3), f(r.energy_wh_per_1k * 1000, 2)] for _, r in front.iterrows()]
    w.table(["Variant", "Test acc.", "Size KB", "gzip KB", "ms / image", "mWh / 1k images"], rows,
            "Pareto-optimal variants (accuracy vs inference energy)", col_widths=[2.6, 0.8, 0.7, 0.7, 0.8, 0.9], size=9)
    w.para("Figure 13 plots all 33 variants. The Pareto front is formed by the MLP variants (cheapest but "
           "inaccurate), the fp16 and pruned Light DS-CNN, and the 50 %-pruned VGG-style CNN, which is "
           f"the most accurate model overall. The recommended deployment model is the 50 %-pruned int8 "
           f"VGG-style CNN: {p50.test_acc:.2%} accuracy in {f(p50.gzip_size_mb*1000,0)} KB compressed, "
           f"{f(bk.gzip_size_mb/p50.gzip_size_mb,1)} times smaller than the original. If one million "
           "predictions a day were served on the test machine, the difference between the most and least "
           "efficient CNN variants would be about "
           f"{f((V[V.base_model!='mlp'].energy_wh_per_1k.max()-V[V.base_model!='mlp'].energy_wh_per_1k.min())*365,1)} kWh "
           "per year per million daily requests.")
    w.figure(FIG / "fig_pareto.png", "Accuracy against inference energy for every variant, with the Pareto front", width=5.4)

    w.heading("4.6 Challenges Encountered", 2)
    w.bullets([
        "**No GPU support in current TensorFlow on Windows.** TensorFlow 2.11 and later only use the GPU "
        "through WSL2. We created a separate environment with TensorFlow 2.10.1 and the CUDA 11 / cuDNN 8 "
        "pip wheels, and added their DLL folders to the search path.",
        "**Slow augmentation on the GPU.** Keras RandomFlip and RandomTranslation layers fell back to a "
        "slow while_loop in TensorFlow 2.10; augmentation was moved into the tf.data input pipeline.",
        "**Slow int8 inference in TensorFlow 2.10 Lite.** The old interpreter ran int8 models about 170 "
        "times slower than float32, so the quantization benchmark was run with the optimised kernels of "
        "TensorFlow 2.21; models were moved between Keras 2 and Keras 3 with a small compatibility shim.",
        "**Measurement precision on Windows.** Intel RAPL counters are not available, so CodeCarbon "
        "estimates CPU power from TDP and load. GPU power is measured directly through NVML. Relative "
        "comparisons are reliable; absolute CPU values are estimates.",
        "**Limited disk space and bandwidth** required moving the project and caches to a second drive.",
    ])
    w.heading("4.7 Possible Improvements", 2)
    w.bullets([
        "Repeat each run several times and report means and confidence intervals.",
        "Use quantization-aware training and structured (channel) pruning, which reduces latency as well "
        "as size, and knowledge distillation into the Light DS-CNN.",
        "Measure wall-plug power with an external meter to validate CodeCarbon estimates.",
        "Benchmark on mobile or edge hardware (for example a Raspberry Pi or Android phone) where int8 "
        "kernels save energy.",
        "Include embodied emissions of the hardware and the energy of hyper-parameter search.",
    ])
    w.heading("4.8 Recommendations", 2)
    w.bullets([
        "Report energy and CO2e next to accuracy for every model, using a tracker such as CodeCarbon.",
        "Measure energy instead of relying on parameter or FLOP counts.",
        "Train on a GPU or accelerator and in a low-carbon region where possible.",
        "Stop training when the accuracy target is met and tune early stopping to the validation noise.",
        "Prune moderately (about 50 %) and quantize before deployment; choose models from the Pareto front.",
    ])

    w.heading("4.9 System Implementation Details", 2)
    w.para("**Code snippets.** The core of Module A is a CodeCarbon tracker and a Keras callback that "
           "records every epoch:", indent=False)
    w.code(CODE_TRACKER)
    w.code(CODE_CALLBACK)
    w.para("Module B prunes with a cubic sparsity schedule and quantizes with the TFLite converter:", indent=False)
    w.code(CODE_PRUNE)
    w.code(CODE_QUANT)
    w.para("**Screenshots of the system.**", indent=False)
    w.figure(FIG / "screen_training_log.png", "Model training process on the GPU with per-epoch energy and CO2e")
    w.figure(FIG / "screen_classify.png", "Prediction results in the Streamlit app (int8 VGG-style CNN)", width=5.6)
    w.figure(FIG / "screen_dashboard.png", "User interface: footprint dashboard", width=5.6)
    w.figure(FIG / "screen_calculator.png", "User interface: yearly serving-emissions calculator", width=5.6)
    w.para(f"**GitHub repository URL:** {REPO}", indent=False)
    w.para(f"**Deployment URL:** {DEPLOY}", indent=False)
    w.heading("4.10 Individual Contribution", 2)
    w.table(["Student", "Contribution"], [
        [f"{TEAM[0][1]} ({TEAM[0][0]})", "Project lead; GPU environment; Module A training and CodeCarbon tracking"],
        [f"{TEAM[1][1]} ({TEAM[1][0]})", "Module B: pruning, quantization and inference benchmarking"],
        [f"{TEAM[2][1]} ({TEAM[2][0]})", "Pandas analysis, metrics and figures; Streamlit app and deployment"],
        [f"{TEAM[3][1]} ({TEAM[3][0]})", "Literature review; report, IEEE paper and presentation"],
    ], "Individual contributions", col_widths=[2.4, 4.1])
    w.heading("4.11 Evaluation of Results", 2)
    w.para("All objectives were met. Energy and emissions were measured for every epoch of every run; "
           "the comparison of architectures, hardware, stopping rules and grids quantified which choices "
           "matter; compression produced a model that is more accurate and about six times smaller than "
           "the baseline; and the demo application runs the compressed models. The main limitation is that "
           "each configuration was run once on one machine, and CPU power is estimated rather than metered.")

    # ------------------------------------------------------------------ Chapter 5
    w.page_break()
    w.heading("Chapter 5: Conclusion and Main Summary", 1)
    w.para("This project measured and reduced the environmental cost of deep learning on a concrete "
           "image classification task. Module A showed that a VGG-style CNN reaches 84.5 % accuracy on "
           f"CIFAR-10 for {f(b.energy_wh,1)} Wh and {f(b.co2_g,1)} g CO2e, that the GPU cut energy per epoch "
           f"by {f(cg.loc['baseline_cnn','energy_ratio_cpu_over_gpu'],1)} times compared with the CPU, and that "
           "a model with fewer operations can still use more energy. Grid carbon intensity changed "
           f"emissions by a factor of about {f(reg.loc['South Africa','baseline_cnn']/reg.loc['Norway','baseline_cnn'],0)}. "
           "Module B showed that 50 % pruning plus int8 quantization gives a smaller and more accurate "
           "model, while aggressive pruning of an already compact network destroys accuracy.")
    w.para("The value of the work is a reusable, open pipeline (CodeCarbon + TensorFlow + Pandas) and a "
           "set of metrics that let any team put energy and carbon next to accuracy when choosing a "
           "model. Small savings per model add up when models are trained many times and serve millions "
           "of requests, which makes measurement a necessary part of responsible AI.")

    # ------------------------------------------------------------------ References
    w.page_break()
    w.heading("References", 1)
    for i, r in enumerate(REFS, 1):
        p = w.para(f"[{i}] {r}", indent=False, space_after=12)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = __import__("docx.shared", fromlist=["Inches"]).Inches(0.4)
        p.paragraph_format.first_line_indent = __import__("docx.shared", fromlist=["Inches"]).Inches(-0.4)

    # ------------------------------------------------------------------ Appendices
    w.page_break()
    w.heading("Appendices", 1)
    w.heading("Appendix A: Repository Structure and How to Run", 2)
    w.code("""app.py                  Streamlit demo
src/config.py           paths, hyper-parameters, CodeCarbon country
src/data.py             CIFAR-10 loading and tf.data augmentation
src/models.py           MLP, VGG-style CNN, Light DS-CNN
src/tracking.py         CodeCarbon tracker and per-epoch callback
src/compression.py      magnitude pruning, TFLite quantization
src/module_a_train.py   Module A
src/module_b_optimize.py  Module B
src/analysis.py         Pandas analysis and figures
results/  figures/  models/tflite/  samples/

cd src
python module_a_train.py
python module_b_optimize.py
python analysis.py
streamlit run ../app.py""")
    w.heading("Appendix B: All Benchmarked Variants", 2)
    rows = [[r.variant.replace(" | ", " / "), f"{r.test_acc:.2%}", f(r.size_mb * 1000, 0),
             f(r.latency_ms_per_img, 3), f(r.energy_wh_per_1k * 1000, 2)] for _, r in V.iterrows()]
    w.table(["Variant", "Test acc.", "Size KB", "ms / image", "mWh / 1k images"], rows,
            "Accuracy, size, latency and energy of all 33 variants (CPU inference, TF 2.21)",
            col_widths=[2.9, 0.8, 0.8, 0.9, 1.1], size=8.5)

    # drop the empty spacer paragraph after the last table (it creates a blank page)
    last = anchor.getprevious()
    if last is not None and last.tag.endswith("}p") and not "".join(last.itertext()).strip():
        last.getparent().remove(last)
    doc.save(out)
    print("saved", out, "figures", w.fig_n, "tables", w.tab_n)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
