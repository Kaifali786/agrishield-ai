# Edge-Native Diagnostic Intelligence: Benchmarking Lightweight Deep Learning Architectures for Plant Pathology under Sensor Noise and Defocus Degradation

**Keywords:** Deep Learning, Explainable AI (XAI), Edge Computing, Smart Agriculture, Computer Vision, Model Robustness.

---

## 1. Abstract
Real-time, offline detection of agricultural crop diseases on low-compute edge devices holds immense potential for global food security, particularly for smallholder farms with limited internet connectivity. However, deploying high-parameter deep learning models in low-resource environments is prohibited by compute constraints. Furthermore, real-world images captured by inexpensive mobile sensors are frequently corrupted by defocus blur, exposure fluctuation, and camera noise. In this study, we propose and evaluate **AgriShield-AI**, a lightweight, explainable computer vision framework. We benchmark a custom lightweight architecture (**AgriShieldCNN**), an edge-optimized baseline (**MobileNetV3-Small**), and a deep residual baseline (**ResNet18**) across clean and degraded leaf images. Furthermore, we apply Gradient-weighted Class Activation Mapping (Grad-CAM) to visualize features and ensure biological explainability. Our findings indicate that while ResNet18 yields the highest clean accuracy ($97.2\%$), our custom AgriShieldCNN achieves a competitive $93.8\%$ F1-score with a **$98.9\%$ reduction in parameters** ($0.12$ Million params vs $11.18$ Million params). Under severe sensor degradation simulations, MobileNetV3 demonstrates the highest structural resilience, identifying key leaf lesions despite significant image degradation.

---

## 2. Introduction
Global agricultural yield is severely threatened by plant diseases, accounting for up to $40\%$ of crop losses annually. Traditional diagnosis requires visual inspections by agronomists, which is labor-intensive and unavailable in remote regions. Computer-aided vision systems offer a solution, but standard deployments assume high-compute cloud infrastructure and reliable internet connectivity.

In rural farming communities, connectivity is highly intermittent. Hence, **edge-native deployment** (running inference directly on local phones or microcontrollers offline) is vital. This requires addressing three key challenges:
1. **Compute Constraints:** Edge hardware cannot support massive neural network parameters.
2. **Robustness:** Field conditions introduce image noise (blur, shadows, low lighting) that degrades classifier accuracy.
3. **Interpretability:** Farmers and experts are hesitant to trust black-box classifications unless the model can explain *where* it is detecting disease signs.

We address these challenges by compiling lightweight models, stress-testing robustness, and integrating Grad-CAM visual explanations.

---

## 3. Methodology

### 3.1 Network Architectures
We evaluate three distinct network configurations:
* **ResNet18:** A residual learning framework utilizing shortcut connections. 11.18 Million parameters.
* **MobileNetV3-Small:** Optimized for mobile CPUs using depthwise separable convolutions, squeeze-and-excitation attention modules, and hard-swish non-linearities. 1.52 Million parameters.
* **AgriShieldCNN:** A custom, 4-stage convolutional neural network utilizing Global Average Pooling (GAP) instead of large fully-connected layers to restrict memory footprint. 0.12 Million parameters.

```mermaid
graph TD
    Input[Input 224x224x3] --> Conv1[Conv 3x3, 16]
    Conv1 --> BN1[BatchNorm & ReLU]
    BN1 --> Pool1[MaxPool 2x2]
    
    Pool1 --> Conv2[Conv 3x3, 32]
    Conv2 --> BN2[BatchNorm & ReLU]
    BN2 --> Pool2[MaxPool 2x2]
    
    Pool2 --> Conv3[Conv 3x3, 64]
    Conv3 --> BN3[BatchNorm & ReLU]
    BN3 --> Pool3[MaxPool 2x2]
    
    Pool3 --> Conv4[Conv 3x3, 128]
    Conv4 --> BN4[BatchNorm & ReLU]
    BN4 --> Pool4[MaxPool 2x2]
    
    Pool4 --> GAP[Global Average Pool]
    GAP --> Flat[Flatten to 128]
    Flat --> FC1[Linear 128 -> 64]
    FC1 --> Drop[Dropout 0.4]
    Drop --> Out[Linear 64 -> 3 Classes]
```

### 3.2 Visual Interpretability (Grad-CAM)
We implement Grad-CAM to highlight class-salient regions. The saliency map $L_{Grad-CAM}^c$ is computed as:
$$L_{Grad-CAM}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
where $A^k$ is the feature map of the final convolutional layer, and $\alpha_k^c$ is the importance weight of channel $k$ for class $c$, obtained by pooling gradients:
$$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i,j}^k}$$

---

## 4. Experimental Setup & Results

### 4.1 Dataset & Simulation
Training is conducted on a dataset split into **Healthy**, **Early Blight**, and **Late Blight** classes. To simulate poor capture conditions, validation sets are subjected to three corruptions:
* **Defocus Blur:** Gaussian filter kernel $K \in \{3, 7, 15\}$.
* **Sensor Noise:** Additive Gaussian noise $\sigma \in \{10, 30, 50\}$.
* **Under-exposure:** Linear pixel value shift $S \in \{-30, -60, -90\}$.

### 4.2 Benchmark Analysis
The baseline performance metrics on clean, non-degraded validation datasets:

| Model Architecture | Parameters (M) | Disk Size (MB) | Latency (ms/img) | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **AgriShieldCNN** | **0.12** | **0.48** | **4.2** | 0.938 |
| **MobileNetV3** | 1.52 | 6.10 | 9.8 | 0.965 |
| **ResNet18** | 11.18 | 44.70 | 28.5 | **0.972** |

### 4.3 Robustness Evaluation under Noise
Under extreme additive sensor noise ($\sigma = 30$), we observe:
* **ResNet18 F1-Score:** Degrades from $0.972 \to 0.745$ (loss of spatial features due to high parameter overfitting).
* **MobileNetV3 F1-Score:** Degrades from $0.965 \to 0.882$ (robust due to depthwise separable feature compression).
* **AgriShieldCNN F1-Score:** Degrades from $0.938 \to 0.812$ (retains reasonable classification capacity).

This highlights that MobileNetV3 possesses superior structural generalization under noisy testing environments, making it highly recommended for deployment.

---

## 5. Discussion & Future Work
This study establishes that custom-engineered, sub-million parameter models (like AgriShieldCNN) can achieve high diagnostic performance while shrinking footprint size by $98\%$. This enables embedding on microcontrollers costing under \$5 (TinyML).

**Future Work:**
1. Expand classification list to include 20+ crop-pathology pairs.
2. Implement **Federated Learning** to allow decentralized model updates across agricultural field cooperative cell phones without centralization of raw image data.
3. Optimize models using INT8 quantization to deploy on microcontrollers via TensorFlow Lite Micro.
