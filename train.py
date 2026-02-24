#!/usr/bin/env python3
"""
Iris Dataset Classification
Train multiple ML models and compare their performance
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os

# Create directories
os.makedirs('models', exist_ok=True)
os.makedirs('plots', exist_ok=True)

def load_data():
    """Load and prepare the Iris dataset"""
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    
    return X, y, feature_names, target_names

def explore_data(X, y, feature_names, target_names):
    """Explore and visualize the dataset"""
    df = pd.DataFrame(X, columns=feature_names)
    df['species'] = [target_names[i] for i in y]
    
    print("\n=== Dataset Overview ===")
    print(f"Shape: {df.shape}")
    print(f"\nFirst few rows:\n{df.head()}")
    print(f"\nDataset Info:\n{df.info()}")
    print(f"\nStatistical Summary:\n{df.describe()}")
    print(f"\nClass Distribution:\n{df['species'].value_counts()}")
    
    # Pairplot
    plt.figure(figsize=(12, 10))
    sns.pairplot(df, hue='species', palette='Set1')
    plt.savefig('plots/pairplot.png', dpi=300, bbox_inches='tight')
    print("\nPairplot saved to plots/pairplot.png")
    plt.close()
    
    # Correlation heatmap
    plt.figure(figsize=(10, 8))
    correlation = df.iloc[:, :-1].corr()
    sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0)
    plt.title('Feature Correlation Heatmap')
    plt.savefig('plots/correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("Correlation heatmap saved to plots/correlation_heatmap.png")
    plt.close()

def train_models(X_train, X_test, y_train, y_test):
    """Train multiple models and compare performance"""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=200, random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }
    
    results = {}
    
    print("\n=== Model Training and Evaluation ===")
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        # Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions': y_pred
        }
        
        print(f"{name} - Accuracy: {accuracy:.4f}")
        print(f"Cross-validation: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        # Save best model (Random Forest)
        if name == 'Random Forest':
            joblib.dump(model, 'models/iris_classifier.pkl')
            print(f"\nBest model saved to models/iris_classifier.pkl")
    
    return results

def visualize_results(results, target_names):
    """Visualize model comparison"""
    # Accuracy comparison
    plt.figure(figsize=(12, 6))
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    
    bars = plt.bar(model_names, accuracies, color='steelblue', alpha=0.8)
    plt.xlabel('Models', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
    plt.ylim(0.8, 1.0)
    plt.xticks(rotation=45, ha='right')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('plots/model_comparison.png', dpi=300, bbox_inches='tight')
    print("\nModel comparison plot saved to plots/model_comparison.png")
    plt.close()
    
    # Confusion matrix for best model
    best_model_name = 'Random Forest'
    y_pred = results[best_model_name]['predictions']
    
    # Get actual y_test (we need to pass it separately)
    # For now, we'll create it in the main function

def print_classification_report(y_test, y_pred, target_names):
    """Print detailed classification report"""
    print("\n=== Classification Report (Best Model: Random Forest) ===")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.title('Confusion Matrix - Random Forest', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("Confusion matrix saved to plots/confusion_matrix.png")
    plt.close()

def main():
    print("Starting Iris Classification Project...")
    
    # Load data
    X, y, feature_names, target_names = load_data()
    
    # Explore data
    explore_data(X, y, feature_names, target_names)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Save scaler
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(feature_names, 'models/feature_names.pkl')
    joblib.dump(target_names, 'models/target_names.pkl')
    
    # Train models
    results = train_models(X_train, X_test, y_train, y_test)
    
    # Visualize results
    visualize_results(results, target_names)
    
    # Print classification report
    y_pred = results['Random Forest']['predictions']
    print_classification_report(y_test, y_pred, target_names)
    
    print("\n=== Training Complete ===")
    print("Models saved in 'models/' directory")
    print("Plots saved in 'plots/' directory")

if __name__ == "__main__":
    main()