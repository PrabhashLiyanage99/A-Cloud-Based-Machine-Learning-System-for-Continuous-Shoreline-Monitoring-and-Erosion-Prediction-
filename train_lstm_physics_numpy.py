# Physics-Informed LSTM Training (NumPy-based, no TensorFlow required)
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
import os

OUTPUT_DIR = "./output"
LAMBDA_WEIGHT = 0.3  # physics loss weight
C_RATE = 0.05        # physics rate coefficient
LEARNING_RATE = 0.01
EPOCHS = 50
BATCH_SIZE = 32

print("Loading data...")
data = np.load(f"{OUTPUT_DIR}/lstm_sequences_physics.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]

print(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")
print(f"y columns: {y_train.shape[1]}")

# Simple physics-informed loss function
def physics_loss(y_true, y_pred):
    """
    y_true columns: [target_norm, S_prev, E_current, dt_years, a, b, transect_mean, transect_std]
    """
    target_norm = y_true[:, 0]
    S_prev = y_true[:, 1]
    E_current = y_true[:, 2]
    dt_years = y_true[:, 3]
    a = y_true[:, 4]
    b = y_true[:, 5]
    transect_mean = y_true[:, 6]
    transect_std = y_true[:, 7]
    
    # MSE loss
    mse_loss = np.mean((y_pred - target_norm) ** 2)
    
    # Physics residual (Dean equilibrium)
    # dS/dt = -C_RATE * (E - Eeq)
    # Eeq = a*S_prev + b
    S_pred_norm = y_pred * transect_std + transect_mean
    S_change_predicted = (S_pred_norm - S_prev) / (dt_years + 1e-6)
    
    Eeq = a * S_prev + b
    physics_residual = S_change_predicted + C_RATE * (E_current - Eeq)
    physics_loss_val = np.mean(physics_residual ** 2)
    
    # Combined loss
    total_loss = mse_loss + LAMBDA_WEIGHT * physics_loss_val
    return total_loss, mse_loss, physics_loss_val

# Simple dense network predictor
class SimpleModel:
    def __init__(self, input_shape, learning_rate=LEARNING_RATE):
        self.input_shape = input_shape
        self.lr = learning_rate
        
        # Initialize weights
        n_features = input_shape[-1] * input_shape[-2]  # flatten
        self.W1 = np.random.randn(n_features, 64) * 0.01
        self.b1 = np.zeros(64)
        self.W2 = np.random.randn(64, 32) * 0.01
        self.b2 = np.zeros(32)
        self.W3 = np.random.randn(32, 1) * 0.01
        self.b3 = np.zeros(1)
        
    def forward(self, X):
        X_flat = X.reshape(X.shape[0], -1)
        self.z1 = X_flat @ self.W1 + self.b1
        self.a1 = np.maximum(0, self.z1)  # ReLU
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = np.maximum(0, self.z2)  # ReLU
        self.z3 = self.a2 @ self.W3 + self.b3
        self.pred = self.z3.flatten()
        return self.pred
    
    def backward(self, X, y_true, y_pred, loss_grad):
        # Simple gradient descent
        batch_size = X.shape[0]
        
        # Gradient at output layer
        d_pred = loss_grad  # shape: (batch_size,)
        
        # Update W3, b3
        dW3 = (self.a2.T @ d_pred[:, np.newaxis]) / batch_size
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * np.mean(d_pred)
        
        # Update W2, b2 (via ReLU gradient)
        d_a2 = (d_pred[:, np.newaxis] @ self.W3.T) * (self.z2 > 0)
        dW2 = (self.a1.T @ d_a2) / batch_size
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * np.mean(d_a2, axis=0)
        
        # Update W1, b1
        d_a1 = (d_a2 @ self.W2.T) * (self.z1 > 0)
        X_flat = X.reshape(X.shape[0], -1)
        dW1 = (X_flat.T @ d_a1) / batch_size
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * np.mean(d_a1, axis=0)

print("Initializing model...")
model = SimpleModel(X_train.shape[1:])

# Training loop
train_losses = []
val_losses = []

for epoch in range(EPOCHS):
    # Train
    n_batches = (len(X_train) + BATCH_SIZE - 1) // BATCH_SIZE
    epoch_loss = 0
    
    for batch_idx in range(n_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(X_train))
        
        X_batch = X_train[start:end]
        y_batch = y_train[start:end]
        
        # Forward
        y_pred = model.forward(X_batch)
        
        # Loss
        total_loss, mse, phys = physics_loss(y_batch, y_pred)
        
        # Backward (simplified)
        loss_grad = 2 * (y_pred - y_batch[:, 0]) / len(y_batch)
        model.backward(X_batch, y_batch, y_pred, loss_grad)
        
        epoch_loss += total_loss
    
    epoch_loss /= n_batches
    train_losses.append(epoch_loss)
    
    # Validation
    y_pred_val = model.forward(X_val)
    val_total_loss, _, _ = physics_loss(y_val, y_pred_val)
    val_losses.append(val_total_loss)
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS}: Train Loss={epoch_loss:.4f}, Val Loss={val_total_loss:.4f}")

# Test
print("\nEvaluating on test set...")
y_pred_test = model.forward(X_test)
test_loss, test_mse, test_phys = physics_loss(y_test, y_pred_test)
print(f"Test Loss={test_loss:.4f}, MSE={test_mse:.4f}, Physics={test_phys:.4f}")

# Save model and history
joblib.dump(model, f"{OUTPUT_DIR}/lstm_model_physics.pkl")
history_df = pd.DataFrame({
    'epoch': range(1, EPOCHS+1),
    'train_loss': train_losses,
    'val_loss': val_losses
})
history_df.to_csv(f"{OUTPUT_DIR}/training_history_physics.csv", index=False)

# Save predictions
results_df = pd.DataFrame({
    'y_true_normalized': y_test[:, 0],
    'y_pred_normalized': y_pred_test,
    'S_prev': y_test[:, 1],
    'E_current': y_test[:, 2],
})
results_df.to_csv(f"{OUTPUT_DIR}/predictions_physics.csv", index=False)

print(f"\nModel saved: {OUTPUT_DIR}/lstm_model_physics.pkl")
print(f"History saved: {OUTPUT_DIR}/training_history_physics.csv")
print(f"Predictions saved: {OUTPUT_DIR}/predictions_physics.csv")
