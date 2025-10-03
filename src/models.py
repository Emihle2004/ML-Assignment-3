import numpy as np

# ============================================================
# Activation functions
# ============================================================

def relu(x):
    return np.maximum(0, x)

def relu_deriv(x):
    return (x > 0).astype(float)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def sigmoid(x):
    # Clip values to avoid overflow in exp
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))



# ============================================================
# Loss functions
# ============================================================

def cross_entropy(y_true, y_pred):
    """Categorical cross-entropy (multi-class, one-hot)."""
    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

def binary_cross_entropy(y_true, y_pred):
    """Binary cross-entropy (binary classification, sigmoid)."""
    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def mse_deriv(y_true, y_pred):
    return (y_pred - y_true) / y_true.shape[0]


# ============================================================
# Single Hidden Layer Neural Network
# ============================================================

class NeuralNetwork:
    def __init__(self, input_dim, hidden_units, output_dim, task="classification"):
        """
        Single hidden layer neural network.
        
        Parameters:
        - input_dim: number of input features
        - hidden_units: number of hidden units (single integer)
        - output_dim: number of classes (classification) or 1 (regression/binary)
        - task: "classification" or "regression"
        """
        self.task = task
        self.output_dim = output_dim
        self.is_binary = (task == "classification" and output_dim == 1)
        
        # Convert hidden_units to single integer if list provided
        if isinstance(hidden_units, list):
            if len(hidden_units) > 1:
                print(f"Warning: NeuralNetwork now uses single hidden layer. Using first element: {hidden_units[0]}")
            self.hidden_units = hidden_units[0]
        else:
            self.hidden_units = hidden_units

        # Weight initialization (He for ReLU)
        self.weights = []
        self.biases = []
        
        # Input to hidden layer
        w1 = np.random.randn(input_dim, self.hidden_units) * np.sqrt(2. / input_dim)
        b1 = np.zeros((1, self.hidden_units))
        self.weights.append(w1)
        self.biases.append(b1)
        
        # Hidden to output layer  
        w2 = np.random.randn(self.hidden_units, output_dim) * np.sqrt(2. / self.hidden_units)
        b2 = np.zeros((1, output_dim))
        self.weights.append(w2)
        self.biases.append(b2)

        # Storage for forward pass (for backward compatibility)
        self.z_values = []
        self.a_values = []

    # ---------------- Forward pass ----------------

    def forward(self, X):
        """Forward pass through the network"""
        self.z_values = []
        self.a_values = [X]

        # Hidden layer
        z1 = np.dot(X, self.weights[0]) + self.biases[0]
        a1 = np.maximum(0, z1)  # ReLU
        self.z_values.append(z1)
        self.a_values.append(a1)

        # Output layer
        z2 = np.dot(a1, self.weights[1]) + self.biases[1]
        self.z_values.append(z2)
        
        if self.task == "classification":
            if self.is_binary:
                # Binary classification - sigmoid
                a2 = 1 / (1 + np.exp(-np.clip(z2, -500, 500)))
            else:
                # Multi-class classification - softmax
                exp_z = np.exp(z2 - np.max(z2, axis=1, keepdims=True))
                a2 = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        else:
            # Regression - linear
            a2 = z2
            
        self.a_values.append(a2)
        return a2

    # ---------------- Backward pass ----------------

    def backward(self, X, y_true):
        """
        Compute gradients of loss w.r.t. weights and biases.
        Returns gradients for all layers.
        """
        grads_w = []
        grads_b = []
        m = X.shape[0]
        
        # Output layer gradients
        if self.task == "classification":
            if self.is_binary:
                # Binary cross-entropy with sigmoid
                delta = (self.a_values[2] - y_true.reshape(-1, 1)) / m
            else:
                # Categorical cross-entropy with softmax  
                delta = (self.a_values[2] - y_true) / m
        else:
            # Mean squared error with linear output
            delta = 2 * (self.a_values[2] - y_true.reshape(-1, 1)) / m

        # Output layer gradients
        grad_w2 = np.dot(self.a_values[1].T, delta)
        grad_b2 = np.sum(delta, axis=0, keepdims=True)
        grads_w.append(grad_w2)
        grads_b.append(grad_b2)

        # Hidden layer gradients
        delta_hidden = np.dot(delta, self.weights[1].T) * (self.z_values[0] > 0)
        grad_w1 = np.dot(X.T, delta_hidden)
        grad_b1 = np.sum(delta_hidden, axis=0, keepdims=True)
        grads_w.insert(0, grad_w1)
        grads_b.insert(0, grad_b1)

        return grads_w, grads_b

    # ---------------- Parameter update ----------------

    def update_params(self, grads_w, grads_b, lr, momentum=None, velocities=None):
        """Update weights and biases using gradients."""
        if momentum is None or momentum == 0:
            # Vanilla gradient descent
            for i in range(len(self.weights)):
                self.weights[i] -= lr * grads_w[i]
                self.biases[i] -= lr * grads_b[i]
            return None
        else:
            # Gradient descent with momentum
            if velocities is None:
                velocities = [[np.zeros_like(w), np.zeros_like(b)]
                             for w, b in zip(self.weights, self.biases)]
            
            for i in range(len(self.weights)):
                velocities[i][0] = momentum * velocities[i][0] - lr * grads_w[i]
                velocities[i][1] = momentum * velocities[i][1] - lr * grads_b[i]
                self.weights[i] += velocities[i][0]
                self.biases[i] += velocities[i][1]
            
            return velocities

   