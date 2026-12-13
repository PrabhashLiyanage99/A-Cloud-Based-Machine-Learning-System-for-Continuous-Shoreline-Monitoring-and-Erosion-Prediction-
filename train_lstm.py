# ============================================================
# FIXED VERSION: Baseline LSTM Training
# Fix: Per-transect normalized target + dropout/regularization
# to fight overfitting
# ============================================================

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

OUTPUT_DIR = "./output"

# ------------------------------------------------------------
# STEP 1: Fixed data load karanna
# ------------------------------------------------------------
data = np.load(f"{OUTPUT_DIR}/lstm_sequences_fixed.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]

print(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

window = X_train.shape[1]
n_features = X_train.shape[2]

# ------------------------------------------------------------
# STEP 2: Model architecture - overfitting wella dropout +
# L2 regularization + simpler architecture add karanawa
# ------------------------------------------------------------
model = models.Sequential([
    layers.LSTM(
        32, return_sequences=True, input_shape=(window, n_features),
        kernel_regularizer=regularizers.l2(0.001)
    ),
    layers.Dropout(0.3),               # ⭐ overfitting weLLa
    layers.LSTM(16, kernel_regularizer=regularizers.l2(0.001)),
    layers.Dropout(0.3),               # ⭐ overfitting weLLa
    layers.Dense(8, activation='relu'),
    layers.Dense(1)
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss='mse', metrics=['mae'])

model.summary()

# ------------------------------------------------------------
# STEP 3: Training - early stopping + reduce learning rate
# ------------------------------------------------------------
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=15, restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6
    ),
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=64,          # ⭐ vadi batch size - overfitting adu karanna
    callbacks=callbacks,
    verbose=1
)

# ------------------------------------------------------------
# STEP 4: Test evaluation
# ------------------------------------------------------------
test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Loss (normalized scale): {test_loss:.4f}")
print(f"Test MAE (normalized scale): {test_mae:.4f}")

# ------------------------------------------------------------
# STEP 5: ⭐ IMPORTANT - Actual meters walata convert karala
# real-world error eka balamu
# ------------------------------------------------------------
transect_stats = pd.read_csv(f"{OUTPUT_DIR}/transect_stats.csv")
meta_df = pd.read_csv(f"{OUTPUT_DIR}/sequence_metadata_fixed.csv")

# Test set eke real transect_std value ganna ona (average ekak
# use karamu approximate karanna, natnam per-sample eken karanna ona)
avg_transect_std = transect_stats["transect_std"].mean()

test_mae_meters = test_mae * avg_transect_std
print(f"\nApproximate Test MAE in meters: {test_mae_meters:.2f} m")
print("(Note: meka approximate value ekak - accurate ekak ta")
print(" per-sample transect_std eken multiply karanna ona)")

# ------------------------------------------------------------
# STEP 6: Save model
# ------------------------------------------------------------
model.save(f"{OUTPUT_DIR}/lstm_model_fixed.keras")
print(f"\nModel saved to {OUTPUT_DIR}/lstm_model_fixed.keras")

# ------------------------------------------------------------
# STEP 7: Training history plot karala save karanna (visual check)
# ------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use('Agg')  # display nathi environment ekaka save karanna
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None
    print("matplotlib not installed; skipping plot generation.")

if plt is not None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history['loss'], label='train_loss')
    axes[0].plot(history.history['val_loss'], label='val_loss')
    axes[0].set_title('Loss over epochs')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()

    axes[1].plot(history.history['mae'], label='train_mae')
    axes[1].plot(history.history['val_mae'], label='val_mae')
    axes[1].set_title('MAE over epochs')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/training_history.png", dpi=150)
    print(f"Training plot saved to {OUTPUT_DIR}/training_history.png")