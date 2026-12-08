"""Shared facts, numbers and references for the report and the IEEE paper."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"

TITLE = "Environmental Sustainability Analysis of Deep Learning Models"
SUBTITLE = "Energy Tracking, Carbon Footprint and Model Compression Trade-offs on CIFAR-10"
TEAM = [("52S21250", "Mahmood Jassim Alansari"),
        ("56J2157", "Weaam Khalid Alkharusi"),
        ("56J22186", "Ibrahim Ali Murad Albalushi"),
        ("56J2120", "Rawan Saif Alyahmadi")]
LECTURER = "Dr. Yusra Alroushdi"
REPO = "https://github.com/itsmahmoodmadenge/DeepLearning_project"
DEPLOY = "[Add the Streamlit Community Cloud URL after deployment]"

A = pd.read_csv(RES / "table_module_a.csv").set_index("model")
V = pd.read_csv(RES / "table_module_b_variants.csv")
P = pd.read_csv(RES / "table_module_b_pruning.csv")
CPU_GPU = pd.read_csv(RES / "table_cpu_vs_gpu.csv").set_index("model")
ES = pd.read_csv(RES / "table_early_stopping.csv")
TARGET = pd.read_csv(RES / "table_energy_to_target.csv")
REGION = pd.read_csv(RES / "table_region_scenarios.csv")
RECALL = pd.read_csv(RES / "table_per_class_recall.csv")

NAMES = {"mlp": "MLP", "baseline_cnn": "VGG-style CNN", "light_cnn": "Light DS-CNN"}

# IEEE-style references (numbered in citation order of the report)
REFS = [
    'E. Strubell, A. Ganesh, and A. McCallum, "Energy and policy considerations for deep learning in NLP," in Proc. 57th Annu. Meeting Assoc. Comput. Linguistics (ACL), 2019, pp. 3645-3650.',
    'R. Schwartz, J. Dodge, N. A. Smith, and O. Etzioni, "Green AI," Commun. ACM, vol. 63, no. 12, pp. 54-63, 2020.',
    'D. Patterson et al., "Carbon emissions and large neural network training," arXiv:2104.10350, 2021.',
    'A. Lacoste, A. Luccioni, V. Schmidt, and T. Dandres, "Quantifying the carbon emissions of machine learning," arXiv:1910.09700, 2019.',
    'P. Henderson, J. Hu, J. Romoff, E. Brunskill, D. Jurafsky, and J. Pineau, "Towards the systematic reporting of the energy and carbon footprints of machine learning," J. Mach. Learn. Res., vol. 21, no. 248, pp. 1-43, 2020.',
    'A. S. Luccioni, S. Viguier, and A.-L. Ligozat, "Estimating the carbon footprint of BLOOM, a 176B parameter language model," J. Mach. Learn. Res., vol. 24, no. 253, pp. 1-15, 2023.',
    'CodeCarbon contributors, "CodeCarbon: Track and reduce CO2 emissions from your computing." [Online]. Available: https://github.com/mlco2/codecarbon',
    'S. Han, H. Mao, and W. J. Dally, "Deep compression: Compressing deep neural networks with pruning, trained quantization and Huffman coding," in Proc. Int. Conf. Learn. Represent. (ICLR), 2016.',
    'M. Zhu and S. Gupta, "To prune, or not to prune: Exploring the efficacy of pruning for model compression," arXiv:1710.01878, 2017.',
    'B. Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2018, pp. 2704-2713.',
    'A. Krizhevsky, "Learning multiple layers of features from tiny images," Univ. Toronto, Tech. Rep., 2009.',
    'K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," in Proc. ICLR, 2015.',
    'A. G. Howard et al., "MobileNets: Efficient convolutional neural networks for mobile vision applications," arXiv:1704.04861, 2017.',
    'S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in Proc. 32nd Int. Conf. Mach. Learn. (ICML), 2015, pp. 448-456.',
    'N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A simple way to prevent neural networks from overfitting," J. Mach. Learn. Res., vol. 15, pp. 1929-1958, 2014.',
    'D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in Proc. ICLR, 2015.',
    'M. Abadi et al., "TensorFlow: A system for large-scale machine learning," in Proc. 12th USENIX Symp. Operating Syst. Design Implement. (OSDI), 2016, pp. 265-283.',
    'ISO/IEC 21031:2024, "Information technology - Software Carbon Intensity (SCI) specification," Int. Org. Standardization, 2024.',
]

# APA 7 versions for the IEEE paper template (which asks for APA 7th edition)
REFS_APA = [
    "Abadi, M., Barham, P., Chen, J., Chen, Z., Davis, A., Dean, J., ... Zheng, X. (2016). TensorFlow: A system for large-scale machine learning. In Proceedings of the 12th USENIX Symposium on Operating Systems Design and Implementation (pp. 265-283). USENIX Association.",
    "CodeCarbon contributors. (n.d.). CodeCarbon: Track and reduce CO2 emissions from your computing [Computer software]. GitHub. https://github.com/mlco2/codecarbon",
    "Han, S., Mao, H., & Dally, W. J. (2016). Deep compression: Compressing deep neural networks with pruning, trained quantization and Huffman coding. In International Conference on Learning Representations.",
    "Henderson, P., Hu, J., Romoff, J., Brunskill, E., Jurafsky, D., & Pineau, J. (2020). Towards the systematic reporting of the energy and carbon footprints of machine learning. Journal of Machine Learning Research, 21(248), 1-43.",
    "Howard, A. G., Zhu, M., Chen, B., Kalenichenko, D., Wang, W., Weyand, T., Andreetto, M., & Adam, H. (2017). MobileNets: Efficient convolutional neural networks for mobile vision applications. arXiv. https://arxiv.org/abs/1704.04861",
    "ISO/IEC. (2024). Information technology - Software Carbon Intensity (SCI) specification (ISO/IEC Standard No. 21031:2024). International Organization for Standardization.",
    "Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D. (2018). Quantization and training of neural networks for efficient integer-arithmetic-only inference. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 2704-2713).",
    "Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In International Conference on Learning Representations.",
    "Krizhevsky, A. (2009). Learning multiple layers of features from tiny images [Technical report]. University of Toronto.",
    "Lacoste, A., Luccioni, A., Schmidt, V., & Dandres, T. (2019). Quantifying the carbon emissions of machine learning. arXiv. https://arxiv.org/abs/1910.09700",
    "Luccioni, A. S., Viguier, S., & Ligozat, A.-L. (2023). Estimating the carbon footprint of BLOOM, a 176B parameter language model. Journal of Machine Learning Research, 24(253), 1-15.",
    "Patterson, D., Gonzalez, J., Le, Q., Liang, C., Munguia, L.-M., Rothchild, D., So, D., Texier, M., & Dean, J. (2021). Carbon emissions and large neural network training. arXiv. https://arxiv.org/abs/2104.10350",
    "Schwartz, R., Dodge, J., Smith, N. A., & Etzioni, O. (2020). Green AI. Communications of the ACM, 63(12), 54-63.",
    "Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. In International Conference on Learning Representations.",
    "Strubell, E., Ganesh, A., & McCallum, A. (2019). Energy and policy considerations for deep learning in NLP. In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (pp. 3645-3650).",
    "Zhu, M., & Gupta, S. (2017). To prune, or not to prune: Exploring the efficacy of pruning for model compression. arXiv. https://arxiv.org/abs/1710.01878",
]

CODE_CALLBACK = '''class EpochEnergyCallback(keras.callbacks.Callback):
    """Measures energy and CO2 of every epoch with CodeCarbon tasks."""
    def on_epoch_begin(self, epoch, logs=None):
        self.tracker.start_task(f"{self.run_name}_epoch{epoch + 1}")

    def on_epoch_end(self, epoch, logs=None):
        data = self.tracker.stop_task()          # EmissionsData of this epoch
        self.rows.append({"epoch": epoch + 1, **emissions_to_dict(data), **logs})'''

CODE_TRACKER = '''tracker = OfflineEmissionsTracker(project_name=f"moduleA_{name}",
                                  country_iso_code="OMN",   # no IP geolocation
                                  measure_power_secs=2)
model.fit(train_ds, validation_data=(x_val, y_val), epochs=30,
          callbacks=[EpochEnergyCallback(tracker, name)])'''

CODE_PRUNE = '''def _sparsity_at(self, step):                  # Zhu & Gupta schedule
    frac = min(step / self.end_step, 1.0)
    return self.target * (1 - (1 - frac) ** 3)

def _update_masks(self, sparsity):              # zero the smallest |w|
    for w in self.vars:
        v = np.abs(w.numpy()); k = int(sparsity * v.size)
        thresh = np.partition(v.ravel(), k - 1)[k - 1]
        self.masks.append(tf.constant((v > thresh).astype(v.dtype)))'''

CODE_QUANT = '''conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep            # 300 training images
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.uint8
conv.inference_output_type = tf.uint8
tflite_int8 = conv.convert()'''


def variant(name):
    return V[V["variant"] == name].iloc[0]
