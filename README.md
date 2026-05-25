# Layout Quality Evaluation System (Portfolio Builder ML)

## 📌 Project Description

This project focuses on building a machine learning-based layout quality evaluation system that can automatically assess the visual quality of digital designs such as posters, UI mockups, or structured canvas layouts.

The system analyzes a design by extracting quantitative visual features from its elements, including spatial arrangement, size distribution, alignment, spacing consistency, overlap, and overall composition structure. These features are then used to train a classification model that predicts whether a layout is visually good or poor.

---

## 🎯 Objectives

- Extract structured visual features from layout designs
- Analyze spatial relationships between design elements
- Train a machine learning model for layout quality classification
- Predict whether a design layout is "good" or "poor"
- Support future applications in design automation and AI-assisted layout generation

---

## 📊 Dataset

This project uses the **Crello / CanvasVAE Dataset** provided by CyberAgent AI Lab.

Due to the large size of the dataset (TFRecord format, multi-GB), it is NOT included in this repository.

📎 Dataset Reference:
https://github.com/CyberAgentAILab/canvas-vae/blob/main/docs/crello-dataset.md

---

## ⚠️ Dataset Setup Instructions

To run this project locally:

1. Download the dataset from the link above
2. Extract it into your project directory (datasets folder) - Folder structure: datasets/canvas-vae_crello-dataset-v2/
3. Update the dataset path in the code 