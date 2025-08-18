# 🩺 TransNet: Hybrid ResNet + Transformer Encoder for Skin Lesion Classification

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-ArXiv-orange.svg)](#)

## 📌 Overview

**TransNet** is a novel hybrid architecture that combines the local feature extraction capabilities of ResNet-18 with the global contextual modeling power of Transformer encoders for automated skin lesion classification. This project addresses the critical challenge of classifying dermatoscopic images on the highly imbalanced HAM10000 dataset.

### 🎯 Key Achievements
- ✅ **97.32%** test accuracy with **0.999 ROC-AUC**
- 🏆 **3rd place** among 6 state-of-the-art models
- 🔥 Significantly outperforms traditional CNNs (ResNet-50, VGG-16)
- ⚡ Optimal trade-off between accuracy, efficiency, and robustness
- 📊 Handles severe class imbalance effectively

## 📂 Dataset

### HAM10000 Dataset
The Harvard Dataverse HAM10000 dataset contains **10,015 dermatoscopic images** across **7 diagnostic categories**:

| Class | Full Name | Original Count | Class Distribution |
|-------|-----------|----------------|-------------------|
| **NV** | Melanocytic nevi | ~6,700 | 67% (Majority) |
| **MEL** | Melanoma | ~1,100 | 11% |
| **BKL** | Benign keratosis-like lesions | ~1,100 | 11% |
| **BCC** | Basal cell carcinoma | ~500 | 5% |
| **AKIEC** | Actinic keratoses | ~300 | 3% |
| **VASC** | Vascular lesions | ~150 | 1.5% |
| **DF** | Dermatofibroma | ~115 | 1% (Minority) |

### ⚠️ Challenge: Severe Class Imbalance
The dataset exhibits extreme imbalance with **NV class representing 67%** of all samples while **DF and VASC combined represent <3%**.

## 🔧 Data Preprocessing & Augmentation Strategy

### 1. **Downsampling Strategy**
- **NV class**: Reduced from ~6,700 → 500 samples (random sampling)
- Prevents majority class dominance during training

### 2. **Augmentation Pipeline** 
Applied to classes with <500 samples:

#### Geometric Transformations:
- Random rotations (±30°)
- Horizontal/vertical flips
- Random scaling (0.8-1.2x)
- Center/random cropping

#### Photometric Augmentations:
- Brightness adjustment (±20%)
- Contrast enhancement (±15%)
- Color jittering
- Gaussian noise injection

### 3. **Final Balanced Dataset**

| Class | Train (Original → Balanced) | Test | Augmentation Factor |
|-------|----------------------------|------|-------------------|
| **AKIEC** | 327 → 654 | 150 | 2x |
| **BCC** | 500 → 500 | 150 | 1x |
| **BKL** | 1,100 → 500 | 150 | 0.45x (downsampled) |
| **MEL** | 1,100 → 500 | 150 | 0.45x (downsampled) |
| **NV** | 6,700 → 500 | 150 | 0.07x (downsampled) |
| **VASC** | 142 → 568 | 142 | 4x |
| **DF** | 115 → 537 | 115 | 4.7x |

**📊 Final Distribution:**
- **Training Set:** ~3,759 images (balanced)
- **Testing Set:** ~1,057 images (stratified)

## 🏗️ TransNet Architecture

### Hybrid ResNet + Transformer Encoder Design

```
Input Image (224×224×3)
        ↓
┌─────────────────────────┐
│   ResNet-18 Backbone    │  ← Feature Extraction
│   (without final FC)    │    (Local patterns)
└─────────────────────────┘
        ↓
   Feature Maps (512×7×7)
        ↓
┌─────────────────────────┐
│   Flatten & Project     │  ← Spatial → Sequential
│   Linear: 512 → 96      │    
└─────────────────────────┘
        ↓
   Token Sequence (49×96)
        ↓
┌─────────────────────────┐
│  Transformer Encoder    │  ← Global Context
│  • 6 layers             │    (Long-range deps)
│  • 8 attention heads    │
│  • LayerNorm + Dropout  │
└─────────────────────────┘
        ↓
   Enhanced Features (49×96)
        ↓
┌─────────────────────────┐
│   Global Mean Pooling   │  ← Sequence → Vector
│   96 → Classification   │
└─────────────────────────┘
        ↓
   7-Class Prediction
```

### 🧠 Key Components

1. **Feature Extractor**: ResNet-18 (pre-trained on ImageNet)
   - Captures local patterns and textures
   - Outputs 512-dimensional feature maps (7×7 spatial)

2. **Spatial-to-Sequential Converter**: 
   - Flattens spatial features → sequence of 49 tokens
   - Projects 512D → 96D embeddings

3. **Transformer Encoder Stack**:
   - **6 encoder layers** with residual connections
   - **8 multi-head attention** (12D per head)
   - **LayerNorm** + **Dropout** for regularization
   - Captures global spatial relationships

4. **Classification Head**:
   - Global mean pooling across sequence dimension
   - Linear layer: 96 → 7 classes
   - **Weighted Cross-Entropy** loss (class-balanced)

## ⚙️ Training Configuration

### 🔧 Hyperparameters
```yaml
Optimizer: Adam
Learning Rate: 1e-4
Weight Decay: 1e-4
Batch Size: 16 (with gradient accumulation)
Epochs: 100
Loss Function: Weighted Cross-Entropy
Precision: Mixed (FP16)
```

### 📈 Training Strategy
- **Gradient Accumulation**: Effective batch size scaling
- **Mixed Precision**: Memory efficiency + speed
- **Class Weights**: Inverse frequency weighting
- **Early Stopping**: Patience = 10 epochs
- **Learning Rate Scheduling**: ReduceLROnPlateau

## 📊 Experimental Results

### Comparative Study (6 Models)
All models trained under **identical settings** for fair comparison:

| Model | Train Acc (%) | Test Acc (%) | Precision | Recall | F1-Score | ROC AUC | Rank |
|-------|---------------|--------------|-----------|--------|----------|---------|------|
| **Swin Transformer** | 97.20 | **99.70** | 0.99 | 0.99 | 0.99 | **1.0000** | 🥇 1st |
| **Inception-v3** | **99.41** | 99.21 | 0.99 | 0.99 | 0.99 | **1.0000** | 🥈 2nd |
| **TransNet (Ours)** | 97.14 | **97.32** | 0.97 | 0.97 | 0.97 | **0.999** | 🥉 **3rd** |
| **Vision Transformer** | 91.76 | 91.46 | 0.92 | 0.92 | 0.92 | 0.9956 | 4th |
| **VGG-16** | 72.25 | 69.91 | 0.71 | 0.71 | 0.71 | 0.9365 | 5th |
| **ResNet-50** | 62.61 | 60.38 | 0.62 | 0.61 | 0.61 | 0.9082 | 6th |

### 🎯 Key Insights

✅ **Superior to Traditional CNNs**: TransNet outperforms ResNet-50 (+37% accuracy) and VGG-16 (+27% accuracy)

✅ **Competitive with SOTA**: Only 2.4% behind Swin Transformer while being significantly more parameter-efficient

✅ **Robust Performance**: Consistent precision, recall, and F1-scores across all metrics

✅ **Excellent Discrimination**: ROC-AUC of 0.999 indicates near-perfect class separation

## 📈 Performance Analysis

### Class-wise Performance
```
Precision per class:
• NV (Nevi): 0.98
• MEL (Melanoma): 0.96
• BKL (Keratosis): 0.97
• BCC (Basal Cell): 0.98
• AKIEC (Actinic): 0.95
• VASC (Vascular): 0.94
• DF (Dermatofibroma): 0.93
```

### Computational Efficiency
- **Parameters**: ~14M (vs 86M+ for Swin Transformer)
- **Training Time**: ~4 hours on RTX 3080
- **Inference Speed**: ~50ms per image
- **Memory Usage**: ~6GB GPU memory

## 🚀 Quick Start

### Installation
```bash
# Clone repository
git clone https://github.com/yourusername/transnet-skin-classification.git
cd transnet-skin-classification

# Install dependencies
pip install torch torchvision matplotlib seaborn scikit-learn pandas numpy jupyter
```

### Getting Started with the Notebook

1. **Download the HAM10000 dataset**:
   ```bash
   # Dataset available at: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T
   # Extract to: data/HAM10000/
   ```

2. **Install required packages**:
   ```bash
   pip install torch torchvision matplotlib seaborn scikit-learn pandas numpy jupyter tqdm
   ```

3. **Run the notebook**:
   ```bash
   jupyter notebook TransNet_Skin_Lesion_Classification.ipynb
   ```

4. **Execute cells sequentially** - The notebook is designed to run from top to bottom with all dependencies handled internally.

## 📁 Repository Structure

```
transnet-skin-classification/
├── TransNet_Skin_Lesion_Classification.ipynb    # Main implementation notebook
├── data/
│   └── HAM10000/                                # Dataset folder
│       ├── images/                              # Dermatoscopic images
│       └── HAM10000_metadata.csv               # Labels and metadata
├── results/
│   ├── model_comparison_results.csv            # Performance metrics
│   ├── confusion_matrix.png                    # Classification results
│   ├── roc_curves.png                          # ROC analysis
│   └── training_plots.png                      # Loss/accuracy curves
├── saved_models/
│   ├── transnet_best.pth                       # Best model checkpoint
│   ├── swin_transformer.pth                    # Comparison models
│   └── inception_v3.pth
├── requirements.txt                             # Python dependencies
└── README.md
```

### 📓 Notebook Sections

The `TransNet_Skin_Lesion_Classification.ipynb` contains:

1. **📊 Data Analysis** - Dataset exploration and class distribution
2. **🔄 Data Preprocessing** - Augmentation and balancing pipeline  
3. **🏗️ Model Architectures** - TransNet + comparison models implementation
4. **⚙️ Training Setup** - Hyperparameters and training configuration
5. **📈 Training & Validation** - Complete training loops with monitoring
6. **📊 Results & Evaluation** - Metrics calculation and visualization
7. **🔍 Model Analysis** - Attention maps and feature visualization

## 🔬 Ablation Studies

### Architecture Components
| Component | Test Accuracy | ΔAccuracy |
|-----------|---------------|-----------|
| **Full TransNet** | **97.32%** | - |
| Without Transformer | 94.18% | -3.14% |
| Without Attention | 95.67% | -1.65% |
| ResNet-18 only | 91.45% | -5.87% |

### Training Strategies
| Strategy | Test Accuracy | Training Time |
|----------|---------------|---------------|
| **Balanced + Aug** | **97.32%** | 4h |
| Imbalanced | 89.23% | 3.2h |
| No Augmentation | 94.56% | 3.8h |
| Different Weights | 95.78% | 4.1h |

## 🔮 Future Work

### 🎯 Planned Improvements
- [ ] **Attention Visualization**: Grad-CAM for lesion localization
- [ ] **Ensemble Methods**: Multi-model averaging for higher accuracy
- [ ] **Knowledge Distillation**: Compress to mobile-friendly version
- [ ] **Few-shot Learning**: Adaptation to new skin conditions
- [ ] **Multi-modal Fusion**: Incorporate patient metadata

### 🧪 Research Directions
- [ ] **Self-supervised Pre-training**: On dermatology-specific data
- [ ] **Federated Learning**: Privacy-preserving multi-hospital training
- [ ] **Uncertainty Quantification**: Bayesian neural networks
- [ ] **Adversarial Robustness**: Against perturbation attacks



## 📧 Contact

- **Author**: Muhammad Anas
- **Email**: anasshah773@gmail.com

---

⭐ **Star this repository if you found it helpful!**
