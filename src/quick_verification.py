# quick_verification.py
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.preprocessing import load_iris
from src.models import NeuralNetwork
from src.optimizers import SGD, SCG, LeapFrog
import numpy as np

def quick_test():
    X_train, X_test, y_train, y_test = load_iris()
    
    # Use a small subset for quick testing
    X_train_small = X_train[:50]
    y_train_small = y_train[:50]
    X_val_small = X_test[:20]
    y_val_small = y_test[:20]
    
    print("Quick verification on Iris dataset (small subset):")
    
    # Test SGD (should work well)
    model = NeuralNetwork(input_dim=X_train_small.shape[1], hidden_units=8, output_dim=3, task="classification")
    optimizer = SGD(model, learning_rate=0.1, momentum=0.9, batch_size=32)
    history = optimizer.train(X_train_small, y_train_small, X_val_small, y_val_small, max_epochs=50, verbose=False)
    print(f"SGD: min_val_loss = {min(history['val_loss']):.6f}")
    
    # Test SCG with better parameters
    model = NeuralNetwork(input_dim=X_train_small.shape[1], hidden_units=8, output_dim=3, task="classification")
    optimizer = SCG(model, sigma=1e-4, lambda_init=1e-6)
    history = optimizer.train(X_train_small, y_train_small, X_val_small, y_val_small, max_epochs=50, verbose=False)
    print(f"SCG: min_val_loss = {min(history['val_loss']):.6f}")
    
    # Test LeapFrog
    model = NeuralNetwork(input_dim=X_train_small.shape[1], hidden_units=8, output_dim=3, task="classification")
    optimizer = LeapFrog(model, dt_initial=0.1, delta=1.0, delta_1=0.001, m=3)
    history = optimizer.train(X_train_small, y_train_small, X_val_small, y_val_small, max_epochs=50, verbose=False)
    print(f"LeapFrog: min_val_loss = {min(history['val_loss']):.6f}")

if __name__ == "__main__":
    quick_test()