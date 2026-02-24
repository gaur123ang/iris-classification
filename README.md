# Iris Classification Project

A machine learning project for classifying Iris flower species using scikit-learn.

## Overview

This project implements multiple machine learning algorithms to classify Iris flowers into three species:
- **Setosa**
- **Versicolor**
- **Virginica**

The classification is based on four features:
- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

## Models Implemented

- Logistic Regression
- Decision Tree
- Random Forest (Best Model)
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

## Project Structure

```
iris-classification/
├── train.py              # Training script
├── predict.py            # Prediction script
├── requirements.txt      # Python dependencies
├── models/              # Trained models (generated)
│   ├── iris_classifier.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   └── target_names.pkl
└── plots/               # Visualizations (generated)
    ├── pairplot.png
    ├── correlation_heatmap.png
    ├── model_comparison.png
    └── confusion_matrix.png
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/gaur123ang/iris-classification.git
cd iris-classification
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

Run the training script to train all models and generate visualizations:

```bash
python train.py
```

This will:
- Load and explore the Iris dataset
- Train multiple ML models
- Compare model performances
- Save the best model (Random Forest)
- Generate visualization plots

### Making Predictions

Use the prediction script to classify new iris flowers:

```bash
python predict.py
```

Enter the measurements when prompted:
```
Sepal Length (cm): 5.1
Sepal Width (cm): 3.5
Petal Length (cm): 1.4
Petal Width (cm): 0.2
```

## Results

The Random Forest classifier achieves **~97% accuracy** on the test set with excellent cross-validation scores.

## Sample Output

```
=== Prediction Results ===
Predicted Species: SETOSA
Confidence: 100.00%

Probabilities for each class:
  setosa: 100.00%
  versicolor: 0.00%
  virginica: 0.00%
```

## Features

- Multiple ML algorithms comparison
- Data exploration and visualization
- Model performance metrics
- Cross-validation scores
- Confusion matrix analysis
- Easy-to-use prediction interface

## Technologies Used

- Python 3.x
- scikit-learn
- pandas
- NumPy
- Matplotlib
- Seaborn

## Author

Gaurang Yadav

## License

MIT License