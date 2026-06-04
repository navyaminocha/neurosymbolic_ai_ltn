# Neuro-Symbolic Biomass Prediction using Multimodal Deep Learning

## Overview

This project explores a neuro-symbolic approach for predicting pasture biomass from images and metadata. The objective is to combine the learning capabilities of deep neural networks with biologically meaningful logical constraints to produce accurate and logically consistent biomass predictions.

The project uses convolutional neural networks (MobileNetV2 and EfficientNet-B0) for visual feature extraction and incorporates symbolic reasoning through a soft rule-based loss function inspired by Logical Tensor Networks (LTNs).

---

## Problem Statement

Predict the following biomass targets:

- Dry_Clover_g
- Dry_Dead_g
- Dry_Green_g
- Dry_Total_g
- GDM_g

using:

- Pasture Images
- State Information
- Species Information
- NDVI Measurements
- Average Height

while ensuring that predictions satisfy biological constraints.

---

## Neuro-Symbolic Framework

### Neural Component

Two CNN architectures were evaluated:

- MobileNetV2
- EfficientNet-B0

The CNN extracts visual features from pasture images.

Metadata is processed through a Multi-Layer Perceptron (MLP).

The image and metadata embeddings are fused into a shared representation which is used to predict all five biomass targets.

### Symbolic Component

Biologically meaningful constraints were introduced:

- Dry_Total_g ≥ Dry_Clover_g
- Dry_Total_g ≥ Dry_Dead_g
- Dry_Total_g ≥ Dry_Green_g

Instead of enforcing these as hard constraints, a soft rule-based loss was used:

```
Total Loss = MSE Loss + λ × Logic Loss
```

where:

- MSE Loss measures prediction error
- Logic Loss discourages violations of biological rules
- λ controls the influence of symbolic reasoning

---

## Model Architecture

```text
Image
  ↓
CNN Backbone
(MobileNetV2 / EfficientNet-B0)
  ↓
Image Features

Metadata
(NDVI, Height, State, Species)
  ↓
MLP
  ↓
Metadata Features

Image Features + Metadata Features
  ↓
Fusion Layer
  ↓
Regression Head
  ↓
5 Biomass Predictions
```

---

## Data Preprocessing

- Removed duplicate image-target entries
- Pivoted target variables into a single row per image
- Label encoded State and Species
- Standardized biomass targets using StandardScaler
- Applied image preprocessing:
  - Resize (224 × 224)
  - Random Horizontal Flip
  - Random Rotation
  - ImageNet Normalization

---


### Key Findings

- MobileNet-v2 achieved the best predictive performance.
- EfficientNet-B0 achieved the best logical consistency. 
- Increasing λ improved logical consistency.
- Symbolic constraints significantly reduced biologically inconsistent predictions.
- Neuro-symbolic learning produced more trustworthy outputs than purely neural approaches.
