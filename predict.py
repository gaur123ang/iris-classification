#!/usr/bin/env python3
"""
Iris Classification - Prediction Script
Make predictions on new iris flower measurements
"""

import joblib
import numpy as np

def load_model():
    """Load trained model and preprocessing objects"""
    model = joblib.load('models/iris_classifier.pkl')
    scaler = joblib.load('models/scaler.pkl')
    feature_names = joblib.load('models/feature_names.pkl')
    target_names = joblib.load('models/target_names.pkl')
    return model, scaler, feature_names, target_names

def predict_iris(sepal_length, sepal_width, petal_length, petal_width):
    """Predict iris species from measurements"""
    model, scaler, feature_names, target_names = load_model()
    
    # Prepare input
    X = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    
    # Scale features
    X_scaled = scaler.transform(X)
    
    # Predict
    prediction = model.predict(X_scaled)[0]
    probabilities = model.predict_proba(X_scaled)[0]
    
    species = target_names[prediction]
    confidence = probabilities[prediction] * 100
    
    return species, confidence, probabilities, target_names

def main():
    print("=== Iris Species Predictor ===")
    print("\nEnter iris flower measurements:")
    
    try:
        sepal_length = float(input("Sepal Length (cm): "))
        sepal_width = float(input("Sepal Width (cm): "))
        petal_length = float(input("Petal Length (cm): "))
        petal_width = float(input("Petal Width (cm): "))
        
        species, confidence, probabilities, target_names = predict_iris(
            sepal_length, sepal_width, petal_length, petal_width
        )
        
        print("\n=== Prediction Results ===")
        print(f"Predicted Species: {species.upper()}")
        print(f"Confidence: {confidence:.2f}%")
        print("\nProbabilities for each class:")
        for name, prob in zip(target_names, probabilities):
            print(f"  {name}: {prob*100:.2f}%")
            
    except FileNotFoundError:
        print("\nError: Model files not found!")
        print("Please run 'python train.py' first to train the model.")
    except ValueError:
        print("\nError: Please enter valid numeric values.")
    except Exception as e:
        print(f"\nError: {e}")

if __name__ == "__main__":
    main()