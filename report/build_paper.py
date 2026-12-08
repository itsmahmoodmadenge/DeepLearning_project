"""Fill the CSDS4208 IEEE paper template with the project content.

python report/build_paper.py <ieee_template.docx> <output.docx>
"""
import copy
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

from content import (A, CPU_GPU, DEPLOY, ES, FIG, LECTURER, NAMES, P, RECALL, REFS_APA, REGION, REPO,
                     TARGET, TEAM, TITLE, V, variant)
from docx_helpers import Writer

W = qn
COL_W = 3.25          # usable width of one column (in)

CODE_PAPER_TRACK = '''tracker = OfflineEmissionsTracker(
    country_iso_code="OMN", measure_power_secs=2)

class EpochEnergyCallback(keras.callbacks.Callback):
  def on_epoch_begin(self, epoch, logs=None):
    self.tracker.start_task(f"epoch{epoch + 1}")
  def on_epoch_end(self, epoch, logs=None):
    data = self.tracker.stop_task()  # energy, CO2e
    self.rows.append({"epoch": epoch + 1,
        **emissions_to_dict(data), **logs})'''

CODE_PAPER_PRUNE = '''def _sparsity_at(self, step):     # Zhu & Gupta
    frac = min(step / self.end_step, 1.0)
    return self.target * (1 - (1 - frac) ** 3)

conv = tf.lite.TFLiteConverter.from_keras_model(m)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep   # 300 images
conv.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.uint8
tflite_int8 = conv.convert()'''


def f(x, nd=1):
    return f"{x:.{nd}f}"


# ---------------------------------------------------------------------- run helpers
def _run(p_el, text=None, size=9, italic=False, bold=False, br=None, highlight=False):
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(W(a), "Times New Roman")
    rpr.append(fonts)
    if bold:
        rpr.append(OxmlElement("w:b"))
    if italic:
        rpr.append(OxmlElement("w:i"))
    if highlight:
        h = OxmlElement("w:highlight"); h.set(W("w:val"), "yellow"); rpr.append(h)
    for tag in ("w:sz", "w:szCs"):
        e = OxmlElement(tag); e.set(W("w:val"), str(int(size * 2))); rpr.append(e)
    r.append(rpr)
    if br is not None:
        b = OxmlElement("w:br")
        if br:
            b.set(W("w:type"), br)
        r.append(b)
    if text is not None:
        t = OxmlElement("w:t"); t.text = text; t.set(qn("xml:space"), "preserve"); r.append(t)
    p_el.append(r)


def _clear_runs(p_el):
    for child in list(p_el):
        if child.tag != W("w:pPr"):
            p_el.remove(child)


def fill_front(doc):
    body = list(doc.element.body.iterchildren())
    # title
    _clear_runs(body[0])
    _run(body[0], TITLE, size=22)
    # students: one per column of a 4-column continuous section
    authors = body[1]
    cols = authors.find(".//" + W("w:cols"))
    cols.set(W("w:num"), "4"); cols.set(W("w:space"), "144")
    _clear_runs(authors)
    for k, (sid, name) in enumerate(TEAM):
        if k:
            _run(authors, br="column", size=9)
        _run(authors, f"{sid} - {name}", size=9)
        _run(authors, br="", size=9)
        _run(authors, "[Specialization]", size=9, italic=True, highlight=True)
        _run(authors, br="", size=9)
        _run(authors, "College of Computing and Information Sciences", size=9, italic=True)
        _run(authors, br="", size=9)
        _run(authors, "Sultanate of Oman", size=9, italic=True)
        _run(authors, br="", size=9)
        _run(authors, "[Email address]", size=9, italic=True, highlight=True)
    # lecturer
    lec = body[3]
    _clear_runs(lec)
    _run(lec, LECTURER, size=9)
    for line in ("College of Computing and Information Sciences", "Sultanate of Oman"):
        _run(lec, br="", size=9); _run(lec, line, size=9, italic=True)
    _run(lec, br="", size=9)
    _run(lec, "[Email address]", size=9, italic=True, highlight=True)
    return body


def heading_factory(doc, anchor, tpl_h1, tpl_h2):
    def make(text, level):
        el = copy.deepcopy(tpl_h1 if level == 1 else tpl_h2)
        _clear_runs(el)
        ppr = el.find(W("w:pPr"))
        ind = ppr.find(W("w:ind"))
        if ind is not None:
            ppr.remove(ind)
        sp = ppr.find(W("w:spacing"))
        sp.set(W("w:before"), "200" if level == 1 else "120")
        sp.set(W("w:after"), "60")
        sp.set(W("w:line"), "240")
        keep = OxmlElement("w:keepNext")
        ppr.insert(1, keep)
        _run(el, text.upper() if level == 1 else text, size=10 if level == 1 else 10,
             bold=level == 1, italic=level == 2)
        anchor.addprevious(el)
    return make


def build(template, out):
    doc = Document(template)
    body = fill_front(doc)
    tpl_h1, tpl_h2 = copy.deepcopy(body[6]), copy.deepcopy(body[7])

    # abstract (body[5]) keeps its paragraph properties
    absp = body[5]
    ppr = absp.find(W("w:pPr"))
    ind = ppr.find(W("w:ind"))
    if ind is not None:
        ppr.remove(ind)
    jc = OxmlElement("w:jc"); jc.set(W("w:val"), "both"); ppr.append(jc)
    _clear_runs(absp)

    # remove the template guidance (keep the final 2-column sectPr)
    for el in body[6:-1]:
        el.getparent().remove(el)
    anchor = doc.element.body[-1]
    # leave room for the header logo above the two-column text
    anchor.find(W("w:pgMar")).set(W("w:top"), "1300")
    # footer: course code, semester and academic year
    foot = doc.sections[0].footer.paragraphs[0]
    runs = foot.runs
    runs[0].text = "CSDS4208-Deep Learning – Fall – 2026-2027"
    for r in runs[1:]:
        r._element.getparent().remove(r._element)

    w = Writer(doc, anchor, body_pt=10, line=1.0, indent=0.18, caption_pt=8, table_pt=8,
               width_in=COL_W, justify=True, h1_pt=10, h2_pt=10)
    H = heading_factory(doc, anchor, tpl_h1, tpl_h2)

    def para(text, **kw):
        p = w.para(text, space_after=kw.pop("space_after", 4), **kw)
        return p

    def bullets(items):
        for it in items:
            p = w._new_par()
            w._add_runs(p, "•\t" + it, 10)
            pf = p.paragraph_format
            pf.left_indent, pf.first_line_indent = Inches(0.2), Inches(-0.15)
            pf.tab_stops.add_tab_stop(Inches(0.2))
            pf.line_spacing, pf.space_after = 1.0, Pt(2)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    b, l, m = A.loc["baseline_cnn"], A.loc["light_cnn"], A.loc["mlp"]
    b8 = variant("baseline_cnn | tflite-int8")
    bk = variant("baseline_cnn | keras-fp32")
    p50 = variant("baseline_cnn_pruned50 | tflite-int8")
    l16 = variant("light_cnn | tflite-fp16")
    cg = CPU_GPU
    reg = REGION.set_index("country")
    es = ES.set_index(["model", "patience"])
    t = TARGET.set_index(["model", "target_val_acc"])
    rc = RECALL.set_index("class")

    # ------------------------------------------------------------------ abstract
    abstract = (
        "Deep learning (DL) models consume electricity when they are trained and used, and on a fossil-heavy "
        "grid that electricity becomes carbon emissions that accuracy-only reporting hides. This paper "
        "presents a measurement and optimisation pipeline built with TensorFlow, CodeCarbon and Pandas. In "
        "Module A, a multilayer perceptron, a VGG-style convolutional network and a lightweight "
        "depthwise-separable CNN were trained on CIFAR-10 on an NVIDIA GTX 1650 GPU while CodeCarbon logged "
        "CPU, GPU and RAM energy and CO2-equivalent emissions for every epoch. In Module B, the networks were "
        "compressed with gradual magnitude pruning and post-training TensorFlow Lite quantization, and 33 "
        "variants were benchmarked for accuracy, size, latency and energy per 1,000 predictions. The "
        f"VGG-style CNN reached {b.test_acc:.1%} test accuracy for {f(b.energy_wh,2)} Wh and {f(b.co2_g,2)} g "
        f"CO2e on the Omani grid. GPU training was {f(cg.loc['baseline_cnn','speedup_x'])} times faster and "
        f"used {f(cg.loc['baseline_cnn','energy_ratio_cpu_over_gpu'])} times less energy per epoch than the "
        "CPU, while the network with 3.5 times fewer operations used more energy. Pruning 50 % of the weights "
        f"followed by int8 quantization gave {p50.test_acc:.1%} accuracy in {f(p50.gzip_size_mb*1000,0)} KB, "
        f"{f(bk.gzip_size_mb/p50.gzip_size_mb)} times smaller than the original. A Streamlit application "
        "demonstrates the compressed models and estimates serving emissions.")
    _run(absp, "Abstract—", size=9, bold=True, italic=True)
    _run(absp, abstract, size=9, bold=True)
    kw = w.para("**Keywords—**Green AI, energy efficiency, carbon footprint, CodeCarbon, pruning, "
                "quantization, sustainable deep learning", indent=False, size=9, space_after=6)
    for r in kw.runs:
        r.italic = True

    # ------------------------------------------------------------------ I. Introduction
    H("Introduction", 1)
    H("Background Information", 2)
    para("Deep learning has improved image recognition and language processing, but its computation has "
         "grown quickly. Strubell et al. (2019) estimated that training one large NLP model with "
         "architecture search can emit as much CO2 as several cars over their lifetime, and Schwartz et al. "
         "(2020) called for \"Green AI\" that reports efficiency next to accuracy. Patterson et al. (2021) "
         "showed that the same training job can differ in emissions by up to two orders of magnitude "
         "depending on hardware, data centre and electricity grid. Tools such as the ML CO2 Impact "
         "calculator (Lacoste et al., 2019) and CodeCarbon (CodeCarbon contributors, n.d.) make it possible "
         "to measure these costs during training.")
    H("Project Objectives", 2)
    bullets([
        "Measure the energy (kWh) and emissions (kg CO2e) of DL training per epoch and per component "
        "(CPU, GPU, RAM) with CodeCarbon (Module A).",
        "Compare architectures, hardware (CPU vs GPU), stopping rules and electricity grids.",
        "Apply pruning and quantization and measure accuracy, size, latency and inference energy (Module B).",
        "Compute sustainable-DL metrics with Pandas and identify Pareto-optimal models.",
        "Deliver a working demo that runs the compressed models and shows the footprint.",
    ])
    H("Significance", 2)
    para("The project turns an abstract concern into numbers a developer can act on, and shows which design "
         "choices matter most. For Oman, where about 95 % of electricity comes from natural gas and oil with "
         "a carbon intensity of about 544 g CO2e/kWh, efficient models translate directly into lower "
         "emissions and support the sustainability goals of Oman Vision 2040.")
    H("Scope", 2)
    para("In scope: CIFAR-10 image classification; three models trained from scratch; tracking of training "
         "and inference energy on one desktop (Intel Core i5-10400F, 16 GB RAM, GTX 1650 4 GB); unstructured "
         "magnitude pruning; post-training quantization; Pandas analysis; a Streamlit demo. Out of scope: "
         "large language models, embodied hardware emissions, water use, cloud or distributed training and "
         "quantization-aware training.")
    H("Methodology Overview", 2)
    para("Figure 1 shows the pipeline. CIFAR-10 is split into training, validation and test sets. Module A "
         "trains the three models under a CodeCarbon tracker. Module B prunes and fine-tunes the CNNs, "
         "converts every model to four TensorFlow Lite formats and benchmarks all variants. A Pandas script "
         "computes the metrics and figures, and a Streamlit app presents the system.")
    w.figure(FIG / "fig_pipeline_rows.png", "Project pipeline from data to deployment")

    # ------------------------------------------------------------------ II. Solution design
    H("Solution Design and Implementation", 1)
    H("Development and Design Process", 2)
    para("The work was iterative and experiment-driven: requirements from the course guideline, environment "
         "set-up and a one-epoch smoke test of every script, Module A training, Module B compression, "
         "analysis, the demo application and documentation. Seeds were fixed (42) and every result is "
         "written to CSV so the analysis can be re-run.")
    H("Tools and Technologies Used", 2)
    w.table(["Tool", "Purpose"], [
        ["Python 3.10", "Programming language"],
        ["TensorFlow 2.10.1 (GPU) / 2.21", "Models, training, TFLite conversion (Abadi et al., 2016)"],
        ["CUDA 11.8 / cuDNN 8.9", "GPU acceleration"],
        ["CodeCarbon 3.3.3", "Energy and CO2e tracking (CPU, GPU via NVML, RAM)"],
        ["Pandas, NumPy, Matplotlib", "Analysis, metrics, figures"],
        ["Streamlit 1.57, Git/GitHub", "Demo application, version control"],
    ], "Tools and technologies", col_widths=[1.35, 1.9])
    H("Solution Overview", 2)
    para("Module A attaches an OfflineEmissionsTracker and a Keras callback that opens a CodeCarbon task at "
         "the start of each epoch and closes it at the end, so every epoch has its own energy and CO2e next "
         "to its loss and accuracy. Module B applies gradual magnitude pruning (Zhu & Gupta, 2017) with a "
         "tracked four-epoch fine-tune, converts every model to TensorFlow Lite in float32, float16, "
         "dynamic-range and full int8 precision (Jacob et al., 2018), and measures three passes over the "
         "10,000 test images. Table 2 lists the metrics computed in Pandas; inference energy is reported per "
         "functional unit as in the Software Carbon Intensity specification (ISO/IEC, 2024).")
    w.table(["Metric", "Definition"], [
        ["Energy (Wh)", "CPU + GPU + RAM energy from CodeCarbon"],
        ["Emissions (g CO2e)", "Energy x grid intensity (Oman 544 g/kWh)"],
        ["Accuracy per Wh", "Test accuracy (%) / training energy"],
        ["g CO2e per acc. point", "Training emissions / test accuracy (%)"],
        ["Energy per 1k predictions", "Inference energy / images x 1,000"],
        ["Pareto optimality", "No variant is both more accurate and cheaper"],
    ], "Sustainable deep learning metrics", col_widths=[1.35, 1.9])
    H("Dataset Description", 2)
    w.table(["Property", "Value"], [
        ["Dataset name", "CIFAR-10"],
        ["Source", "Krizhevsky (2009), via Keras"],
        ["Number of samples", "60,000 (50,000 train + 10,000 test)"],
        ["Split used", "45,000 train / 5,000 val / 10,000 test"],
        ["Features", "32 x 32 x 3 RGB pixels scaled to [0, 1]"],
        ["Classes (10)", "airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck"],
        ["Augmentation", "Random flip, random shift up to 4 px (CNNs)"],
    ], "CIFAR-10 dataset summary", col_widths=[1.05, 2.2])
    w.figure(FIG / "fig_dataset_examples.png", "Example CIFAR-10 test images, six per class")
    H("Model Architecture", 2)
    para("**Type of model.** Two convolutional neural networks and one multilayer perceptron were built. "
         "CNNs share weights across the image and capture local patterns, which suits image classification. "
         "The VGG-style CNN (Simonyan & Zisserman, 2015) is the accuracy baseline; the Light DS-CNN follows "
         "MobileNet (Howard et al., 2017) and uses depthwise-separable convolutions to cut operations; the MLP "
         "shows that more parameters do not mean better accuracy.")
    para("**Layers.** Conv2D (3 x 3) learns spatial features; BatchNormalization stabilises training; "
         "MaxPooling2D halves the resolution; Dropout (0.2 to 0.5) reduces overfitting; DepthwiseConv2D plus "
         "a 1 x 1 Conv2D forms a separable block; GlobalAveragePooling2D or Flatten produce a vector; Dense "
         "layers classify.")
    para("**Activation, loss and optimizer.** Hidden layers use ReLU (ReLU6 in the Light DS-CNN, which is "
         "robust to quantization) and the output uses softmax. The loss is sparse categorical "
         "cross-entropy, L = -log p(y). The optimizer is Adam (Kingma & Ba, 2015) with learning rate 0.001 "
         "(0.0001 for pruning fine-tune).")
    w.table(["Model", "Params", "MACs", "Key layers"], [
        ["MLP", f"{int(m.params):,}", f"{f(m.macs_m,1)} M", "Dense 512-256-10"],
        ["VGG-style CNN", f"{int(b.params):,}", f"{f(b.macs_m,1)} M", "3 x (2 Conv-BN-ReLU, Pool, Dropout)"],
        ["Light DS-CNN", f"{int(l.params):,}", f"{f(l.macs_m,1)} M", "Conv + 6 DS blocks + GAP"],
    ], "Model architectures (MACs per image)", col_widths=[0.8, 0.65, 0.5, 1.3])
    w.figure(FIG / "fig_arch_baseline_cnn_rows.png", "Architecture of the VGG-style CNN")
    w.figure(FIG / "fig_arch_light_cnn_rows.png", "Architecture of the Light DS-CNN")
    H("Model Training", 2)
    w.table(["Parameter", "Value"], [
        ["Training / validation / test", "45,000 / 5,000 / 10,000 images"],
        ["Epochs", "30 (4 per pruning fine-tune)"],
        ["Batch size", "64"],
        ["Learning rate", "0.001 Adam (0.0001 fine-tune)"],
        ["Hardware", "GTX 1650 4 GB GPU, i5-10400F, 16 GB RAM"],
        ["Energy tracking", "CodeCarbon offline, every 2 s, Oman grid"],
    ], "Training configuration", col_widths=[1.3, 1.95])
    para("All models were trained with the settings in Table 5 on the GPU. CodeCarbon reads GPU power from "
         "the NVIDIA driver (NVML) and estimates CPU power from TDP and load. The same models were also "
         "trained for three epochs on the CPU only to compare hardware.")

    # ------------------------------------------------------------------ III. Results
    H("Results and Recommendations", 1)
    H("Model Evaluation", 2)
    rows = []
    for k in ("mlp", "baseline_cnn", "light_cnn"):
        r = A.loc[k]
        rows.append([NAMES[k], f"{r.test_acc:.1%}", f(r.test_loss, 2), f(r.energy_wh, 2), f(r.co2_g, 2),
                     f(r.acc_per_wh, 1)])
    w.table(["Model", "Acc.", "Loss", "Wh", "g CO2e", "Acc/Wh"], rows,
            "Module A results (30 epochs, GPU)", col_widths=[0.95, 0.45, 0.4, 0.45, 0.5, 0.5])
    para(f"Table 6 summarises Module A. The VGG-style CNN achieved the best test accuracy, {b.test_acc:.2%} "
         f"with loss {f(b.test_loss,3)}, followed by the Light DS-CNN at {l.test_acc:.2%}. The MLP reached "
         f"only {m.test_acc:.2%} with three times more parameters, because dense layers ignore spatial "
         "structure. Figure 5 shows that validation accuracy of both CNNs tracks training accuracy, so they "
         "generalise well. In the confusion matrix (Figure 6), ship "
         f"({rc.loc['ship','recall']:.0%}) and automobile ({rc.loc['automobile','recall']:.0%}) have the highest "
         f"recall, while cat ({rc.loc['cat','recall']:.0%}) and dog ({rc.loc['dog','recall']:.0%}) are confused "
         "most often.")
    w.figure(FIG / "fig_training_curves.png", "Training vs validation accuracy and loss")
    w.figure(FIG / "fig_confusion_matrix.png", "Confusion matrix of the VGG-style CNN (test set)", width=2.9)
    H("Energy and Carbon Footprint of Training", 2)
    para(f"Training all three models used {f(A.energy_wh.sum(),1)} Wh and emitted {f(A.co2_g.sum(),1)} g CO2e. "
         f"For the VGG-style CNN the GPU drew {b.gpu_energy_kwh / b.train_energy_kwh:.0%} of the energy, the "
         f"CPU {b.cpu_energy_kwh / b.train_energy_kwh:.0%} and RAM {b.ram_energy_kwh / b.train_energy_kwh:.0%}. "
         f"Fewer operations did not mean less energy: the Light DS-CNN needs {f(b.macs_m / l.macs_m,1)} times "
         f"fewer MACs yet used {f(l.energy_wh / b.energy_wh,2)} times more energy, because depthwise "
         "convolutions are memory-bound on GPUs and each epoch took longer "
         f"({f(l.s_per_epoch,1)} s vs {f(b.s_per_epoch,1)} s). Energy must be measured, not inferred from "
         "FLOPs. The VGG-style CNN reached 75 % validation accuracy after "
         f"{int(t.loc[('baseline_cnn',0.75),'epoch'])} epochs, "
         f"{t.loc[('baseline_cnn',0.75),'energy_wh'] / b.energy_wh:.0%} of the full energy budget.")
    w.figure(FIG / "fig_training_footprint.png", "Training energy, emissions and accuracy per Wh")
    rows = []
    for k in ("mlp", "baseline_cnn", "light_cnn"):
        r = cg.loc[k]
        rows.append([NAMES[k], f(r.wh_per_epoch_cpu, 3), f(r.wh_per_epoch_gpu, 3), f(r.speedup_x, 1) + "x",
                     f(r.energy_ratio_cpu_over_gpu, 1) + "x"])
    w.table(["Model", "CPU Wh/ep", "GPU Wh/ep", "Speed-up", "Saving"], rows,
            "CPU vs GPU training per epoch", col_widths=[0.95, 0.6, 0.6, 0.55, 0.55])
    para("The GPU draws more power than the CPU (about 90 W vs 48 W for the machine) but finishes "
         f"{f(cg.loc['baseline_cnn','speedup_x'],1)} times sooner, so energy per epoch fell "
         f"{f(cg.loc['baseline_cnn','energy_ratio_cpu_over_gpu'],1)} times (Table 7). Replaying the logged "
         "validation losses showed that early stopping with patience 3 would have stopped the VGG-style CNN at "
         f"epoch {int(es.loc[('baseline_cnn',3),'stop_epoch'])}, saving "
         f"{f(es.loc[('baseline_cnn',3),'energy_saved_pct'],0)} % of the energy but losing "
         f"{100*(es.loc[('baseline_cnn',3),'val_acc_full'] - es.loc[('baseline_cnn',3),'val_acc_restored']):.0f} "
         "accuracy points; patience must match the noise of the validation curve. Because emissions are "
         "energy times grid intensity, the same run would emit "
         f"{f(reg.loc['Norway','baseline_cnn'],2)} g in Norway, {f(reg.loc['Oman','baseline_cnn'],2)} g in Oman "
         f"and {f(reg.loc['South Africa','baseline_cnn'],2)} g in South Africa (Figure 8), a factor of "
         f"{f(reg.loc['South Africa','baseline_cnn']/reg.loc['Norway','baseline_cnn'],0)}.")
    w.figure(FIG / "fig_region_scenarios.png", "Emissions of the same runs on different grids")
    H("Optimisation Strategies (Module B)", 2)
    rows = []
    for _, r in P.iterrows():
        rows.append([NAMES[r.model], f"{r.target_sparsity:.0%}", f"{r.test_acc:.1%}",
                     f(r.finetune_energy_kwh * 1000, 2), f(r.int8_gzip_mb * 1000, 0)])
    w.table(["Model", "Sparsity", "Acc.", "Tune Wh", "int8 KB"], rows,
            "Pruning results (gzip size of int8 model)", col_widths=[0.95, 0.55, 0.5, 0.6, 0.65])
    para(f"**Pruning.** At 50 % sparsity both CNNs became more accurate (VGG-style {P.iloc[0].test_acc:.2%}, "
         f"Light {P.iloc[3].test_acc:.2%}) because the low-learning-rate fine-tune acted as extra training "
         "(Table 8). The VGG-style CNN kept "
         f"{P.iloc[1].test_acc:.1%} at 75 % and {P.iloc[2].test_acc:.1%} at 90 %, while the compact Light DS-CNN "
         f"fell to {P.iloc[4].test_acc:.1%} and {P.iloc[5].test_acc:.1%}. Each fine-tune cost about "
         f"{f(P.iloc[0].finetune_energy_kwh*1000,1)} Wh.")
    para("**Quantization.** Post-training quantization cut size about 2 times (float16) and 4 times "
         f"(int8) with almost no loss: the int8 VGG-style CNN scored {b8.test_acc:.2%} against "
         f"{bk.test_acc:.2%} in float32 (Figure 9). On the x86 CPU, int8 did not lower inference energy because "
         "the float32 kernels are highly optimised and int8 adds quantize steps; the gain appears on edge "
         "hardware with integer units (Jacob et al., 2018). The float16 Light DS-CNN was the most efficient "
         f"CNN at {f(l16.energy_wh_per_1k*1000,2)} mWh per 1,000 images.")
    w.figure(FIG / "fig_quantization.png", "Size, accuracy and inference energy per quantization mode")
    para("Figure 10 plots all 33 variants against inference energy. The Pareto front holds the MLP variants, "
         "the float16 and pruned Light DS-CNN and the 50 %-pruned VGG-style CNN, the most accurate model. "
         f"The recommended deployment model is the 50 %-pruned int8 VGG-style CNN: {p50.test_acc:.2%} accuracy "
         f"in {f(p50.gzip_size_mb*1000,0)} KB, {f(bk.gzip_size_mb/p50.gzip_size_mb,1)} times smaller than the "
         "original, consistent with Deep Compression (Han et al., 2016).")
    w.figure(FIG / "fig_pareto.png", "Accuracy vs inference energy of all variants with the Pareto front")
    H("Challenges Encountered", 2)
    para("TensorFlow 2.11 and later have no native GPU support on Windows, so a separate TensorFlow 2.10.1 "
         "environment with CUDA 11 and cuDNN 8 wheels was built. Keras augmentation layers fell back to a slow "
         "loop on the GPU and were moved into the tf.data pipeline. The TensorFlow 2.10 Lite interpreter ran "
         "int8 models about 170 times slower than float32, so quantization was benchmarked with TensorFlow "
         "2.21. Intel RAPL counters are not available on Windows, so CPU power is estimated from TDP.")
    H("Possible Improvements", 2)
    para("Repeat each run to report confidence intervals; use quantization-aware training, structured pruning "
         "and distillation; validate CodeCarbon with a wall-plug meter; benchmark on edge hardware; and include "
         "embodied emissions and hyper-parameter search energy (Luccioni et al., 2023).")
    H("Recommendations", 2)
    para("Report energy and CO2e next to accuracy for every model (Henderson et al., 2020); measure energy "
         "instead of relying on FLOP counts; train on an accelerator in a low-carbon region; stop training when "
         "the target is met; and prune moderately and quantize before deployment, choosing models from the "
         "Pareto front.")

    # ------------------------------------------------------------------ IV. System implementation
    H("System Implementation Details", 1)
    H("Code Snippets", 2)
    para("Module A records every epoch with a CodeCarbon task:", indent=False)
    w.code(CODE_PAPER_TRACK, size=7)
    para("Module B prunes with a cubic schedule and quantizes with the TFLite converter:", indent=False)
    w.code(CODE_PAPER_PRUNE, size=7)
    H("Screenshots of the System", 2)
    w.figure(FIG / "screen_training_log.png", "Model training process with per-epoch energy and CO2e")
    w.figure(FIG / "screen_classify.png", "Prediction results in the Streamlit app")
    w.figure(FIG / "screen_dashboard.png", "User interface: footprint dashboard")
    H("GitHub Repository URL", 2)
    para(REPO, indent=False)
    H("Deployment URL", 2)
    para(DEPLOY, indent=False)

    # ------------------------------------------------------------------ V. References (APA 7)
    H("References", 1)
    for r in sorted(REFS_APA):
        p = w.para(r, indent=False, size=8, space_after=3, align=WD_ALIGN_PARAGRAPH.LEFT)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)

    # ------------------------------------------------------------------ VI. Contribution
    H("Individual Contribution", 1)
    w.table(["Student", "Contribution"], [
        [f"{TEAM[0][1]} ({TEAM[0][0]})", "Project lead; GPU set-up; Module A training and tracking"],
        [f"{TEAM[1][1]} ({TEAM[1][0]})", "Module B pruning, quantization, benchmarks"],
        [f"{TEAM[2][1]} ({TEAM[2][0]})", "Pandas analysis and figures; Streamlit app"],
        [f"{TEAM[3][1]} ({TEAM[3][0]})", "Literature review; report and paper"],
    ], "Individual contributions", col_widths=[1.45, 1.8])

    last = anchor.getprevious()
    if last is not None and last.tag.endswith("}p") and not "".join(last.itertext()).strip():
        last.getparent().remove(last)
    doc.save(out)
    print("saved", out, "figures", w.fig_n, "tables", w.tab_n)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
