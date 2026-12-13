# ============================================================
# STEP C: Physics-Informed LSTM Training
# Loss = MSE(predicted, actual) + lambda * Physics_Residual
# Physics_Residual = Dean equilibrium disequilibrium law
# ============================================================

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

OUTPUT_DIR = "./output"
LAMBDA_WEIGHT = 0.3     # ⭐ hyperparameter - 0.1, 0.3, 0.5, 1.0 try karanna
C_RATE = 0.05           # ⭐ physics rate coefficient - tune karanna puluwan

# ------------------------------------------------------------
# STEP 1: Data load karanna (y eke extra columns physics ekata)
# ------------------------------------------------------------
data = np.load(f"{OUTPUT_DIR}/lstm_sequences_physics.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]

# y columns: [target_norm, S_prev, E_current, dt_years, a, b, transect_mean, transect_std]
print(f"Train: {X_train.shape} | y_train columns: {y_train.shape[1]}")

window = X_train.shape[1]
n_features = X_train.shape[2]

# ------------------------------------------------------------
# ⭐ STEP 2: Custom Physics-Informed Loss Function
# ------------------------------------------------------------
def physics_informed_loss(lambda_weight, c_rate):
    def loss_fn(y_true, y_pred):
        # y_true eke columns ekata ekak split karanawa
        target_norm    = y_true[:, 0:1]
        S_prev         = y_true[:, 1:2]
        E_current      = y_true[:, 2:3]
        dt_years       = y_true[:, 3:4]
        a              = y_true[:, 4:5]
        b              = y_true[:, 5:6]
        transect_mean  = y_true[:, 6:7]
        transect_std   = y_true[:, 7:8]

        # --- 1. Standard data loss (MSE) ---
        mse_loss = tf.reduce_mean(tf.square(target_norm - y_pred))

        # --- 2. Physics residual (Dean equilibrium) ---
        # Predicted S eka actual meters walata convert karanawa
        S_pred = y_pred * transect_std + transect_mean

        # Eeq(S_prev) = a*S_prev + b  (equilibrium energy for previous position)
        E_eq = a * S_prev + b

        # Physics eken expected change eka:
        # dS/dt = C * sqrt(E) * (Eeq - E)
        expected_dS = c_rate * tf.sqrt(tf.maximum(E_current, 1e-6)) * (E_eq - E_current) * dt_years

        # Model eken labena actual change eka
        actual_dS = S_pred - S_prev

        # Residual - physics law eka kiyana change ekatai, model eke
        # change ekatai atara wenasa
        physics_residual = tf.reduce_mean(tf.square(actual_dS - expected_dS))

        # --- 3. Combined loss ---
        # physics residual eke units (meters^2) wenas nisa, scale
        # karaganna ona - normalize karanawa transect_std^2 eken
        physics_residual_scaled = physics_residual / tf.reduce_mean(tf.square(transect_std))

        total_loss = mse_loss + lambda_weight * physics_residual_scaled
        return total_loss

    return loss_fn


def data_mae_metric(y_true, y_pred):
    """Standard MAE - target_norm kotasa witharak balanawa (monitoring sadaha)"""
    target_norm = y_true[:, 0:1]
    return tf.reduce_mean(tf.abs(target_norm - y_pred))


# ------------------------------------------------------------
# STEP 3: Model architecture (fixed script ekema)
# ------------------------------------------------------------
model = models.Sequential([
    layers.LSTM(32, return_sequences=True, input_shape=(window, n_features),
                kernel_regularizer=regularizers.l2(0.001)),
    layers.Dropout(0.3),
    layers.LSTM(16, kernel_regularizer=regularizers.l2(0.001)),
    layers.Dropout(0.3),
    layers.Dense(8, activation='relu'),
    layers.Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=physics_informed_loss(LAMBDA_WEIGHT, C_RATE),
    metrics=[data_mae_metric]
)

model.summary()

# ------------------------------------------------------------
# STEP 4: Training
# ------------------------------------------------------------
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=15,
                                       restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                           patience=5, min_lr=1e-6),
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)

# ------------------------------------------------------------
# STEP 5: Test evaluation + meters walata convert karanna
# ------------------------------------------------------------
y_pred_norm = model.predict(X_test).flatten()

target_norm_test = y_test[:, 0]
transect_mean_test = y_test[:, 6]
transect_std_test = y_test[:, 7]

actual_meters = target_norm_test * transect_std_test + transect_mean_test
pred_meters = y_pred_norm * transect_std_test + transect_mean_test

test_mae_meters = np.mean(np.abs(actual_meters - pred_meters))
print(f"\n[Physics-Informed Model] Test MAE (meters): {test_mae_meters:.2f} m")

model.save(f"{OUTPUT_DIR}/lstm_model_physics.keras")
print(f"Model saved to {OUTPUT_DIR}/lstm_model_physics.keras")

print("\n--- Compare karanna ---")
print(f"Baseline model MAE: (train_lstm_fixed.py eken labuna value eka check karanna)")
print(f"Physics-informed model MAE: {test_mae_meters:.2f} m")
print(f"\nLAMBDA_WEIGHT = {LAMBDA_WEIGHT} widiyata try karala,")
print("0.1, 0.5, 1.0 wagema wenas karala kohomada change wenne kiyala balanna.")