import numpy as np
from copy import deepcopy
from .models import cross_entropy, mse, binary_cross_entropy



# ============================================================
# Base class
# ============================================================

class NeuralNetworkOptimizer:
    """Base class for optimizers."""
    def __init__(self, network, **kwargs):
        self.network = network
        self.params = kwargs

    def step(self, X, y):
        raise NotImplementedError

    def train(self, *args, **kwargs):
        raise NotImplementedError


# ============================================================
# Stochastic Gradient Descent (SGD)
# ============================================================

class SGD(NeuralNetworkOptimizer):
    """Stochastic Gradient Descent with momentum and step decay LR schedule."""

    def __init__(self, network, learning_rate=0.01, momentum=0.0, batch_size=32,
                 lr_schedule=None):
        super().__init__(network,
                         learning_rate=learning_rate,
                         momentum=momentum,
                         batch_size=batch_size,
                         lr_schedule=lr_schedule)

        self.lr = learning_rate
        self.momentum = momentum
        self.batch_size = batch_size
        self.lr_schedule = lr_schedule

        # Initialize velocities for momentum
        if momentum > 0:
            self.velocities = [[np.zeros_like(w), np.zeros_like(b)]
                            for w, b in zip(network.weights, network.biases)]
        else:
            self.velocities = None


    def _get_lr(self, epoch):
        """Step-decay learning rate schedule."""
        if self.lr_schedule and self.lr_schedule.get("type") == "step_decay":
            drop = self.lr_schedule.get("drop", 0.5)
            epochs_drop = self.lr_schedule.get("epochs_drop", 10)
            return self.lr * (drop ** (epoch // epochs_drop))
        return self.lr

    def step(self, X_batch, y_batch, lr):
        """One forward-backward-update step."""
        y_pred = self.network.forward(X_batch)
        grads_w, grads_b = self.network.backward(X_batch, y_batch)
        self.velocities = self.network.update_params(
            grads_w, grads_b, lr=lr,
            momentum=self.momentum if self.momentum > 0 else None,
            velocities=self.velocities
        )
        return y_pred

    def train(self, X_train, y_train, X_val, y_val,
              max_epochs=100, patience=10, batch_size=None, verbose=False):
        if batch_size is None:
            batch_size = self.batch_size

        history = {"train_loss": [], "val_loss": [], "lrs": []}
        best_val_loss = float("inf")
        best_weights = deepcopy(self.network.weights)
        best_biases = deepcopy(self.network.biases)
        patience_counter = 0

        for epoch in range(max_epochs):
            # Adjust LR
            current_lr = self._get_lr(epoch)
            history["lrs"].append(current_lr)

            # Shuffle
            indices = np.arange(X_train.shape[0])
            np.random.shuffle(indices)
            X_train, y_train = X_train[indices], y_train[indices]

            # Mini-batch training
            for start in range(0, X_train.shape[0], batch_size):
                end = start + batch_size
                X_batch, y_batch = X_train[start:end], y_train[start:end]
                self.step(X_batch, y_batch, lr=current_lr)

            # Compute losses
            y_train_pred = self.network.forward(X_train)
            y_val_pred = self.network.forward(X_val)

            if self.network.task == "classification":
                if self.network.is_binary:
                    train_loss = binary_cross_entropy(y_train, y_train_pred)
                    val_loss = binary_cross_entropy(y_val, y_val_pred)
                else:
                    train_loss = cross_entropy(y_train, y_train_pred)
                    val_loss = cross_entropy(y_val, y_val_pred)
            else:
                train_loss = mse(y_train, y_train_pred)
                val_loss = mse(y_val, y_val_pred)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = deepcopy(self.network.weights)
                best_biases = deepcopy(self.network.biases)
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        # Restore best weights
        self.network.weights = best_weights
        self.network.biases = best_biases

        return history


# ============================================================
# Scaled Conjugate Gradient (SCG, Møller 1993)
# ============================================================

class SCG:
    """Scaled Conjugate Gradient optimizer (Møller, 1993)."""

    def __init__(self, network, sigma=1e-4, lambda_init=1e-6, max_lambda=1e12):
        self.network = network
        self.sigma = float(sigma)
        self.lambda_k = float(lambda_init)
        self.lambda_bar = 0.0
        self.max_lambda = float(max_lambda)

    def _loss(self, X, y, predictions=None):
        if predictions is None:
            predictions = self.network.forward(X)
        if self.network.task == "classification":
            if self.network.is_binary:
                return binary_cross_entropy(y, predictions)
            else:
                return cross_entropy(y, predictions)
        else:
            return mse(y, predictions)


    def _count_params(self):
        return sum(w.size + b.size for w, b in zip(self.network.weights, self.network.biases))

    def _flatten_params(self):
        return np.concatenate([w.flatten() for w in self.network.weights] +
                              [b.flatten() for b in self.network.biases])

    def _set_params_from_flat(self, flat_params):
        idx = 0
        new_weights, new_biases = [], []
        for w, b in zip(self.network.weights, self.network.biases):
            w_size = w.size; b_size = b.size
            w_flat = flat_params[idx:idx+w_size]; idx += w_size
            b_flat = flat_params[idx:idx+b_size]; idx += b_size
            new_weights.append(w_flat.reshape(w.shape))
            new_biases.append(b_flat.reshape(b.shape))
        self.network.weights, self.network.biases = new_weights, new_biases

    def _flatten_grads(self, grads_w, grads_b):
        return np.concatenate([g.flatten() for g in grads_w] +
                              [g.flatten() for g in grads_b])

    def train(self, X_train, y_train, X_val, y_val,
                max_epochs=200, patience=10, tol=1e-6, verbose=False):
            n_params = self._count_params()

            weights_best = deepcopy(self.network.weights)
            biases_best = deepcopy(self.network.biases)
            best_val_loss = float("inf")
            patience_counter = 0

            # Step 1: Initialize
            _ = self.network.forward(X_train)
            grad_w, grad_b = self.network.backward(X_train, y_train)
            r = -self._flatten_grads(grad_w, grad_b)
            p = r.copy()
            k = 1
            success = True

            history = {"train_loss": [], "val_loss": [], "grad_norm": [], "lambda": []}

            for epoch in range(max_epochs):
                # --- Step 2: Calculate second order information ---
                if success:
                    p_norm = np.linalg.norm(p)
                    sigma_k = (self.sigma / p_norm) if p_norm > 0 else self.sigma
                    
                    # Get current weights and gradient
                    w_k = self._flatten_params()
                    grad_k = self._flatten_grads(grad_w, grad_b)

                    # Calculate s_k = E"(w_k)p_k
                    self._set_params_from_flat(w_k + sigma_k * p)
                    _ = self.network.forward(X_train)
                    grad_w_plus, grad_b_plus = self.network.backward(X_train, y_train)
                    grad_k_plus = self._flatten_grads(grad_w_plus, grad_b_plus)
                    self._set_params_from_flat(w_k)  # Restore original weights

                    s_k = (grad_k_plus - grad_k) / sigma_k
                    delta_k = np.dot(p, s_k)

                # --- Step 3: Scale s_k ---
                pp = np.dot(p, p)
                delta_k_scaled = delta_k + (self.lambda_k - self.lambda_bar) * pp
                
                # --- Step 4: Make Hessian positive definite if needed ---
                if delta_k_scaled <= 0:
                    self.lambda_bar = 2.0 * (self.lambda_k - delta_k / pp) if pp > 0 else 2.0 * self.lambda_k
                    delta_k_scaled = -delta_k + self.lambda_k * pp
                    self.lambda_k = self.lambda_bar

                if delta_k_scaled <= 0:
                    self.lambda_k = self.lambda_k * 10.0
                    delta_k_scaled = -delta_k + self.lambda_k * pp
                    self.lambda_bar = self.lambda_k

                # --- Step 5: Calculate step size ---
                mu_k = np.dot(p, r)
                if np.abs(delta_k_scaled) < 1e-20 or np.abs(mu_k) < 1e-20:
                    if verbose:
                        print(f"Numerical issues at epoch {epoch+1}")
                    break

                alpha_k = mu_k / delta_k_scaled

                # --- Step 6: Calculate comparison parameter ---
                w_k = self._flatten_params()
                E_k = self._loss(X_train, y_train)
                
                w_k_plus = w_k + alpha_k * p
                self._set_params_from_flat(w_k_plus)
                E_k_plus = self._loss(X_train, y_train)
                
                Delta_k = 2.0 * delta_k * (E_k - E_k_plus) / (mu_k ** 2)

                # --- Step 7: Check for successful reduction ---
                if Delta_k >= 0:
                    # Successful step - keep new weights
                    success = True
                    
                    # Calculate new gradient at new position
                    _ = self.network.forward(X_train)
                    grad_w_new, grad_b_new = self.network.backward(X_train, y_train)
                    r_new = -self._flatten_grads(grad_w_new, grad_b_new)
                    
                    # Reset lambda_bar
                    self.lambda_bar = 0.0

                    # Restart or conjugate direction
                    if (k % n_params) == 0:
                        p = r_new.copy()
                    else:
                        beta_k = (np.dot(r_new, r_new) - np.dot(r_new, r)) / mu_k
                        p = r_new + beta_k * p

                    # Reduce lambda if good progress
                    if Delta_k >= 0.75:
                        self.lambda_k = max(self.lambda_k * 0.25, 1e-16)

                    # Update state
                    grad_w, grad_b = grad_w_new, grad_b_new
                    r = r_new
                    grad_norm = np.linalg.norm(r)
                    train_loss = E_k_plus
                    
                    k += 1  # Only increment k on successful steps
                else:
                    # Unsuccessful step - revert to old weights
                    self.lambda_bar = self.lambda_k
                    success = False
                    self._set_params_from_flat(w_k)
                    grad_norm = np.linalg.norm(r)
                    train_loss = E_k

                # --- Step 8: Increase lambda if necessary ---
                if Delta_k < 0.25:
                    self.lambda_k = self.lambda_k + delta_k_scaled * (1.0 - Delta_k) / pp if pp > 0 else self.lambda_k
                    if self.lambda_k > self.max_lambda:
                        self.lambda_k = self.max_lambda

                # Validation loss 
                y_val_pred = self.network.forward(X_val)
                val_loss = self._loss(X_val, y_val, predictions=y_val_pred)

                history["train_loss"].append(train_loss)
                history["val_loss"].append(val_loss)
                history["grad_norm"].append(grad_norm)
                history["lambda"].append(self.lambda_k)

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    weights_best = deepcopy(self.network.weights)
                    biases_best = deepcopy(self.network.biases)
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        if verbose:
                            print(f"Early stopping at epoch {epoch+1}")
                        break

                # Convergence check
                if grad_norm < tol:
                    if verbose:
                        print(f"Converged at epoch {epoch+1}, grad_norm={grad_norm:.3e}")
                    break

            self.network.weights = weights_best
            self.network.biases = biases_best
            return history


class LeapFrog:
    """
    LFOP1(b) - LeapFrog Optimizer version 1(b).
    Improved dynamic method for unconstrained minimization with adaptive time step control.

    Reference:
    - Snyman, J.A. (1983). "An improved version of the original leapfrog dynamic method 
      for unconstrained minimization: LFOP1(b)". Applied Mathematical Modelling, 7(3), 216-218.
    - Snyman, J.A. (1982). "A new and dynamic method for unconstrained minimization". 
      Applied Mathematical Modelling, 6(6), 449-462.
    """

    def __init__(self, network, dt_initial=0.5, delta=100.0, delta_1=0.001, m=3):
        """
        Args:
            network: Neural network model with forward/backward methods
            dt_initial: Initial time step Δt
            delta: Maximum allowed step size δ
            delta_1: Time step magnification increment
            m: Consecutive gradient angle violations before time step reduction
        """
        self.network = network
        self.dt_initial = dt_initial
        self.delta = delta
        self.delta_1 = delta_1
        self.m = m

    def _loss(self, X, y, predictions=None):
        if predictions is None:
            predictions = self.network.forward(X)
        if self.network.task == "classification":
            if self.network.is_binary:
                return binary_cross_entropy(y, predictions)
            else:
                return cross_entropy(y, predictions)
        else:
            return mse(y, predictions)


    def _flatten_params(self):
        return np.concatenate([w.flatten() for w in self.network.weights] +
                              [b.flatten() for b in self.network.biases])

    def _set_params_from_flat(self, flat_params):
        idx = 0
        new_weights, new_biases = [], []
        for w, b in zip(self.network.weights, self.network.biases):
            w_size = w.size
            b_size = b.size
            w_flat = flat_params[idx:idx+w_size]; idx += w_size
            b_flat = flat_params[idx:idx+b_size]; idx += b_size
            new_weights.append(w_flat.reshape(w.shape))
            new_biases.append(b_flat.reshape(b.shape))
        self.network.weights = new_weights
        self.network.biases = new_biases

    def _flatten_grads(self, grads_w, grads_b):
        return np.concatenate([g.flatten() for g in grads_w] +
                              [g.flatten() for g in grads_b])


    def train(self, X_train, y_train, X_val, y_val,
            max_epochs=1000, patience=20, tol=1e-5, verbose=False):
        """
        LFOP1(b) training method - strictly following Snyman (1983) paper.
        
        Key corrections:
        - Magnification formula: p = 1 + N*delta_1 (multiplicative, not additive)
        - N resets to 1 (not 0) when angle check fails
        - Proper sequencing of steps as per paper
        """
        # Early stopping setup
        weights_best = deepcopy(self.network.weights)
        biases_best = deepcopy(self.network.biases)
        best_val_loss = float("inf")
        patience_counter = 0

        # Step 1: Initialize counters and state (paper: i=0, j=2, s=0, p=1, k=-1)
        i = 0
        j = 2
        k = -1
        s = 0
        p = 1.0
        N = 0  # Number of consecutive successful steps
        dt = self.dt_initial

        # Step 2: Compute initial gradient (a_0) and velocity (v_0)
        _ = self.network.forward(X_train)
        grad_w, grad_b = self.network.backward(X_train, y_train)
        a_k = -self._flatten_grads(grad_w, grad_b)  # a_0 = -∇F(x_0)
        v_k = 0.5 * a_k * dt  # v_0 = 0.5 * a_0 * Δt

        # Keep flattened positions for midpoint operations
        x_flat = self._flatten_params()  # x_k (current position)
        x_prev_flat = x_flat.copy()      # x_{k-1} (previous position)

        history = {"train_loss": [], "val_loss": [], "grad_norm": [], "dt": [], "velocity_norm": []}

        while k < max_epochs:
            # Step 3: Increment k
            k += 1

            # Store previous state for midpoint calculations
            x_prevprev_flat = x_prev_flat.copy()  # x_{k-1}
            x_prev_flat = x_flat.copy()           # x_k
            v_prev = v_k.copy()
            a_prev = a_k.copy()

            # Compute candidate step length: ||Δx_k|| = ||v_k|| * Δt
            v_norm = np.linalg.norm(v_k)
            dx_norm = v_norm * dt

            # Step 4: Step size limiting
            if dx_norm >= self.delta:
                # Scale velocity to meet maximum step size δ
                if v_norm > 0:
                    v_k = (self.delta / (dt * v_norm)) * v_k
                    dx_norm = self.delta
            
            # Step 5a: Time step magnification (only if step is within bounds)
            if dx_norm < self.delta:
                # Check if this would be a successful step
                # Successful if a_{k+1} · a_k > 0 AND ||Δx_k|| < δ
                # We need to evaluate at the next position to check the angle
                
                # Apply magnification based on accumulated successful steps
                p = 1.0 + N * self.delta_1
                dt = p * self.dt_initial

            # Step 5b: Time step reduction (if s >= m)
            if s >= self.m:
                dt = dt / 2.0
                # Move to midpoint between x_k and x_{k-1}
                x_flat = 0.5 * (x_prev_flat + x_prevprev_flat)
                # Adjust velocity: v_k = (v_k + v_{k-1})/4
                v_k = (v_k + v_prev) / 4.0
                s = 0
                
                # Update position and recompute gradient at midpoint
                self._set_params_from_flat(x_flat)
                _ = self.network.forward(X_train)
                grad_w, grad_b = self.network.backward(X_train, y_train)
                a_k = -self._flatten_grads(grad_w, grad_b)
                
                # Update previous position tracking
                x_prev_flat = x_flat.copy()

            # Step 5: Position update x_{k+1} = x_k + v_k * Δt
            x_next_flat = x_flat + v_k * dt
            self._set_params_from_flat(x_next_flat)

            # Step 6: Compute new gradient and velocity
            # a_{k+1} = -∇F(x_{k+1})
            _ = self.network.forward(X_train)
            grad_w, grad_b = self.network.backward(X_train, y_train)
            a_next = -self._flatten_grads(grad_w, grad_b)
            
            # v_{k+1} = v_k + a_{k+1} * Δt
            v_next = v_k + a_next * dt

            # Step 7a: Gradient angle check
            # If a_{k+1} · a_k > 0: s = 0
            # Else: s = s + 1, p = 1
            angle_dot = np.dot(a_next, a_k)
            
            if angle_dot > 0:
                s = 0
                # Successful step: increment N if ||Δx_k|| < δ
                if dx_norm < self.delta:
                    N += 1
            else:
                s += 1
                p = 1.0
                N = 1  # Reset to 1, not 0 (per paper)

            # Step 7: Convergence check
            grad_norm = np.linalg.norm(a_next)
            if grad_norm <= tol:
                if verbose:
                    print(f"Converged at epoch {k}, grad_norm={grad_norm:.2e}")
                # Commit final state
                x_flat = x_next_flat.copy()
                a_k = a_next.copy()
                v_k = v_next.copy()
                break

            # Step 8: Kinetic energy check (velocity magnitude)
            v_next_norm = np.linalg.norm(v_next)
            v_k_norm = np.linalg.norm(v_k)
            
            if v_next_norm > v_k_norm:
                # Kinetic energy increasing - continue normally
                i = 0
                x_flat = x_next_flat.copy()
                a_k = a_next.copy()
                v_k = v_next.copy()
            else:
                # Step 8-9: Kinetic energy decreasing - restart procedure
                # Move to midpoint and adjust velocity
                x_mid = 0.5 * (x_next_flat + x_flat)
                self._set_params_from_flat(x_mid)
                x_flat = x_mid.copy()
                i += 1
                
                if i < j:
                    # Step 9 (i < j case)
                    # v_{k+1} = (v_{k+1} + v_k) / 2, then continue to Step 6
                    v_k = 0.5 * (v_next + v_k)
                    k += 1
                    
                    # Recompute acceleration at midpoint
                    _ = self.network.forward(X_train)
                    grad_w, grad_b = self.network.backward(X_train, y_train)
                    a_k = -self._flatten_grads(grad_w, grad_b)
                    
                    # Update velocity with new acceleration
                    v_k = v_k + a_k * dt
                else:
                    # Step 9 (i >= j case)
                    # Set v_{k+1} = 0, j = 1, continue to Step 6
                    v_k = np.zeros_like(v_k)
                    j = 1
                    k += 1
                    
                    # Recompute acceleration
                    _ = self.network.forward(X_train)
                    grad_w, grad_b = self.network.backward(X_train, y_train)
                    a_k = -self._flatten_grads(grad_w, grad_b)
                    
                    # Update velocity
                    v_k = v_k + a_k * dt

            # Record metrics
            train_loss = self._loss(X_train, y_train, predictions=self.network.forward(X_train))
            val_loss = self._loss(X_val, y_val, predictions=self.network.forward(X_val))

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["grad_norm"].append(grad_norm)
            history["dt"].append(dt)
            history["velocity_norm"].append(np.linalg.norm(v_k))

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                weights_best = deepcopy(self.network.weights)
                biases_best = deepcopy(self.network.biases)
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    if verbose:
                        print(f"Early stopping at epoch {k}")
                    break

            if verbose and k % 50 == 0:
                print(f"Epoch {k}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}, "
                    f"grad_norm={grad_norm:.3e}, dt={dt:.3e}, v_norm={np.linalg.norm(v_k):.3e}, N={N}")

        # Restore best weights
        self.network.weights = weights_best
        self.network.biases = biases_best
        
        if verbose:
            final_train_loss = self._loss(X_train, y_train, predictions=self.network.forward(X_train))
            final_val_loss = self._loss(X_val, y_val, predictions=self.network.forward(X_val))
            print(f"\nTraining complete:")
            print(f"  Final train loss: {final_train_loss:.6f}")
            print(f"  Best val loss: {best_val_loss:.6f}")
            print(f"  Total epochs: {k}")
        
        return history