# Implementation of "Rethinking Gating Mechanism in Sparse MoE: Handling Arbitrary Modality Inputs with Confidence-Guided Gate"

## 1. The Repository Folder Structure

First, create this new directory structure on your local machine. You can set this up directly in VS Code or your preferred IDE.

```text
Official-ConfSMoE/
├── datasets/
│   ├── __init__.py
│   └── dataloader.py        # Loads their exact benchmark datasets (e.g., CMU-MOSI, MM-IMDb, etc.)
├── models/
│   ├── __init__.py
│   ├── conf_gate.py         # Step 1: The core SOTA contribution (Confidence Gate)
│   ├── experts.py           # Step 2: The Expert networks
│   └── conf_smoe.py         # Step 3: The complete MoE wrapper
├── utils/
│   ├── __init__.py
│   └── tools.py             # Metrics and modality masking (dropout) functions
├── main.py                  # The centralized training loop
└── requirements.txt
```

# Proto-MoE: Prototype-Guided Imputation for Sparse Mixture-of-Experts

This repository contains the official PyTorch implementation and experimental framework comparing **Conf-SMoE** (2025 State-of-the-Art) with our novel contribution, **Proto-MoE**.

This research focuses on solving the problem of **Missing Modalities** (sensor dropout) in Multimodal Machine Learning. We demonstrate that while current SOTA architectures rely on random memory sampling to impute missing data, utilizing Semantic Class Prototypes with Temperature-Scaled Soft Blending yields significantly higher robustness and accuracy.

---

## 🏗️ Architecture Overview



### 1. The Baseline: Conf-SMoE (2025 SOTA)
Conf-SMoE handles missing modalities using a Two-Stage Imputation Module and a Confidence-Guided Gate:

* **Pre-Imputation (ModalityMemoryBank):** When a sensor drops out, the model retrieves 10 random past healthy samples of that modality from a rolling memory buffer and averages them together to create a generic guess.
* **Post-Imputation (SparseCrossAttention):** The surviving sensors are used as Keys/Values in a sparse cross-attention mechanism to refine the generic guess.

> **The Flaw:** In highly imbalanced datasets, randomly sampling past instances is mathematically dangerous. It often results in injecting neutral "noise" or data from the majority class into a minority class sample, corrupting the routing mechanism.

### 2. Our Contribution: Proto-MoE
Proto-MoE eliminates random memory sampling and introduces a **Global Prototype Bank**. Instead of randomly guessing, the model learns the exact mathematical cluster center (signature) for every class and modality.

Our uncompromised mathematical architecture introduces three key upgrades:

1. **Exponential Moving Average (EMA) Prototypes:** During training, healthy sensor data updates class-specific prototypes using EMA, filtering out noise and creating perfect semantic representations (e.g., *"The perfect IMU Fall signature"*).
2. **Temperature-Scaled Soft Blending:** During inference, the model uses Cosine Similarity on surviving sensors to guess the missing class. To prevent "Confident Errors" (blindly forcing the wrong prototype if surviving sensors are ambiguous), the model uses Softmax temperature scaling to mathematically blend prototypes based on similarity confidence.
3. **Temporal Mean-Pooling & Orthogonality Loss (L_orth):** We collapse temporal dimensions to ensure shift-invariance during matching. Furthermore, L_orth actively penalizes the model if class prototypes become too similar, ensuring strict latent space separation.

---

## 📊 Experimental Setup

To rigorously test the imputation modules, we utilized the **CMU-MOSI** dataset (Sentiment Analysis via Text, Audio, Vision) with an aggressive **30%** simulated missing modality rate.

* **Model Dimensions:** Hidden Size = 128
* **Experts:** 4 Experts, Top-2 Routing
* **Missing Rate:** 30% across all modalities
* **Epochs:** 50
* **Optimizer:** Adam (LR: 3e-4)
* **Hardware:** Tested on standard CUDA environment

---

## 🏆 Results & Ablation Study

The experiments demonstrate that Proto-MoE successfully outperforms the SOTA baseline, achieving higher overall accuracy and displaying superior robustness when the most critical sensor (Text) is intentionally dropped.

### Overall Performance

| Metric | Conf-SMoE (Baseline) | Proto-MoE (Ours) | Improvement |
| :--- | :--- | :--- | :--- |
| **Overall Accuracy** | 68.37% | **70.85%** | + 2.48% |
| **F1-Score** | 67.55% | **69.99%** | + 2.44% |
| **AUC-ROC** | **76.06%** | 73.32% | *(See Note Below)* |

### Target Modality Ablation (The "w/o Text" Stress Test)
In CMU-MOSI, the Text modality contains ~80% of the predictive power. Dropping it forces the model to rely entirely on its Imputation Module.

| Scenario | Conf-SMoE Accuracy | Proto-MoE Accuracy |
| :--- | :--- | :--- |
| **Complete Data** | 67.06% | **72.16%** |
| **w/o Text (Critical)** | 55.98% | **57.29%** |
| **w/o Audio** | **71.57%** | 69.68% |
| **w/o Vision** | 68.37% | **70.99%** |

**Analysis of the "Confident Error":**
Initial tests of Proto-MoE using a hard argmax fetch resulted in a performance drop (51.02%) when Text was removed. Because Audio/Vision are weak predictors in MOSI, the similarity matching occasionally guessed the wrong class and injected a highly confident, but incorrect, prototype. By implementing **Temperature-Scaled Soft Blending**, Proto-MoE dynamically weights the prototypes based on the ambiguity of the surviving sensors. This mathematical refinement successfully rescued the network, beating Conf-SMoE's random sampling by **+1.31%** in the harshest ablation scenario.

---

## 🚀 Future Work: Application to UP-Fall & IoT Edge

While CMU-MOSI served as an excellent, computationally lightweight sandbox to validate the autograd safety and mathematical validity of the Proto-MoE architecture, its true potential lies in highly imbalanced, high-redundancy datasets.

Our next phase applies Proto-MoE to the **UP-Fall Dataset** (IMU, EEG, Camera) within a Federated Learning Edge IoT environment.

* Unlike NLP datasets, physiological and kinematic sensors exhibit massive **Cross-Modal Redundancy**.
* If a Camera feed drops during a fall, the surviving Ankle IMU will provide near 99% similarity confidence to the "Fall" prototype.
* Consequently, Proto-MoE will fetch pure, unadulterated "Fall Camera Data" for imputation, preventing the dangerous "random guesses" of standard Conf-SMoE in critical healthcare applications.
