# Explainable Deep Learning for Brain Tumor Classification Using MRI Images

## Project Description
Deep learning classification project of brain tumors through MRI images. The data is divided into four different categories of MRI scans which are glioma, meningioma, pituitary tumor, and no tumor. The study evaluates multiple models which use pretrained weights or not, and employs Grad-CAM technology to demonstrate how specific image areas affected the model's prediction results.

## Dataset
Dataset used: Brain Tumor MRI Dataset  
Source: Kaggle – Masoud Nickparvar

Download and place the dataset in the project folder with the original training and testing folders available before running the scripts below.

## Project Structure
BI & Data Mining Project/
│
├── data_preprocessing.py
├── dataset_loader.py
├── train_test_split.py
├── explore_data.py
├── train_model.py
├── evaluate_model.py
├── gradcam_visualization.py
├── README.md
│
└── models/
    ├── baseline_cnn.py
    └── resnet_model.py

## Requirements
- Python 3.10+
- torch
- torchvision
- scikit-learn
- matplotlib
- numpy
- pillow

Install dependencies with:
pip install torch torchvision scikit-learn matplotlib numpy pillow

## How to Run

### 1. Split the dataset
python train_test_split.py

### 2. Explore the dataset
python explore_data.py

### 3. Train a model
python train_model.py

Set the model type inside `train_model.py`:
- baseline
- resnet_pretrained
- resnet_scratch

### 4. Evaluate the model
python evaluate_model.py

Set the same model type inside `evaluate_model.py` as the one used during training.

### 5. Generate Grad-CAM visualization
python gradcam_visualization.py

## Model Options
Available model types:
- `baseline`
- `resnet_pretrained`
- `resnet_scratch`

## Output Files
Training produces model checkpoints such as:
- `baseline_best.pth`
- `resnet_pretrained_best.pth`
- `resnet_scratch_best.pth`

Training history files:
- `baseline_history.pth`
- `resnet_pretrained_history.pth`
- `resnet_scratch_history.pth`

For testing purposes, these have been included in the repository to allow evaluation and Grad-CAM visualization without needing to retrain the models.

Evaluation prints:
- test accuracy
- classification report
- confusion matrix

Grad-CAM produces:
- original MRI image
- heatmap overlay


## Notes
This project is intended for educational and research purposes only. It is not a medical diagnostic system.