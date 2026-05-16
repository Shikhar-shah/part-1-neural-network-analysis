# Part 1: Neural Network Fundamentals and Training Behavior Analysis

## Overview

This project builds and analyzes a feed-forward neural network to predict **customer churn** using a structured dataset of 2,000 telecom customers. The objective is to demonstrate how neural networks learn — through forward pass, loss calculation, backpropagation, and parameter updates — while achieving strong predictive performance.

**Dataset Source:** [AI Project Synthetic Datasets (Google Drive)](https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing)  
**Dataset File Used:** `part_1_neural_network_analysis/customer_churn_nn.csv`

---

## Dataset Summary

| Property | Value |
|---|---|
| Rows | 2,000 |
| Columns | 17 (16 features + 1 target) |
| Target | `churn` (0 = retained, 1 = churned) |
| Missing Values | None |
| Class Distribution | 1,969 retained (98.5%) / 31 churned (1.5%) |

---

## Approach & Steps

### Task 1: Dataset Understanding
- Loaded and explored the CSV: shape, dtypes, missing values, statistical summary
- Identified 4 categorical and 12 numerical features
- Noted severe class imbalance (98.5% vs 1.5%) — addressed with `class_weight`

### Task 2: Data Preprocessing
- Dropped `customer_id` (non-predictive identifier)
- Applied one-hot encoding to categorical columns: `region`, `plan_type`, `contract_type`, `payment_method`
- Scaled all numerical features with `StandardScaler`
- 80/20 stratified train-test split (1,600 train / 400 test)

### Task 3: Neural Network Architecture
```
Input (24 features)
  → Dense(64/128, activation) → BatchNorm → Dropout(0.2)
  → [Dense(64, activation) → BatchNorm → Dropout(0.2)]  [Config B/C only]
  → Dense(32, activation) → BatchNorm → Dropout(0.2)
  → Dense(1, sigmoid)
```
- Loss: `binary_crossentropy`
- Optimizer: `Adam`
- Class weights applied to handle imbalance

### Task 4: Training & Evaluation
- Best model (Config C): **96.25% test accuracy, ROC-AUC = 0.8849**
- Evaluated with confusion matrix, classification report, and ROC-AUC

### Task 5: Hyperparameter Experiments

| Config | Architecture | Activation | LR | Epochs | Batch | Train Acc | Test Acc | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| A (Baseline) | [64, 32] | relu | 0.001 | 50 | 32 | 99.25% | 98.25% | 0.8418 |
| B (Deeper) | [128, 64, 32] | relu | 0.001 | 50 | 32 | 98.00% | 95.50% | 0.8333 |
| C (tanh + low LR) | [64, 32] | tanh | 0.0005 | 80 | 16 | 97.37% | 96.25% | **0.8849** |
| D (High LR) | [64, 32] | relu | 0.01 | 50 | 32 | 97.81% | 95.50% | 0.8435 |

Config C achieved the best ROC-AUC with tanh activation and a lower learning rate.

### Task 6: Final Reflection

**Weights and Biases:** Weights are learnable parameters that scale the input signals connecting neurons across layers. Biases are additional parameters that shift the activation threshold, allowing the model to fit data even when all inputs are zero. Together, they define the transformation each layer applies.

**Why Activation Functions?** Without activation functions, the network is just a chain of linear transformations — equivalent to a single linear model regardless of depth. Non-linear activations (ReLU, tanh, sigmoid) allow the network to learn complex, non-linear patterns in data.

**Learning Rate Effects:** A very high learning rate causes the optimizer to overshoot the loss minimum — training becomes unstable, loss oscillates or diverges. A very low learning rate causes extremely slow convergence and the model may get stuck in a local minimum or not finish training in reasonable time. Config D (lr=0.01) showed early instability before stabilizing.

**Overfitting/Underfitting:** Config A showed a ~1% train-test accuracy gap and high ROC-AUC on training, suggesting mild overfitting. The severe class imbalance made accuracy misleading — the model could achieve 98.5% by predicting all "not churned". This is why ROC-AUC is a better metric here. Dropout and BatchNormalization in all configs helped regularize the models.

---

## Repository Structure

```
part-1-neural-network-analysis/
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── model_comparison_table.csv
    ├── model_comparison_table.png
    └── evaluation_outputs.png
```

---

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```
