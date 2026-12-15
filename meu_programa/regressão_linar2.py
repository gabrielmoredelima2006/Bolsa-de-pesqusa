import shutil
import time
from math import sqrt
from pathlib import Path
from datetime import datetime

import numpy as np
from numpy import concatenate
from scipy import stats

from pandas import read_csv, DataFrame

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

from matplotlib import pyplot

import keras
from keras.models import Sequential
from keras.layers import Dense, LSTM, Input
from keras.utils import plot_model
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from keras.callbacks import EarlyStopping

SEED = 42
np.random.seed(SEED)
keras.utils.set_random_seed(SEED)

BASE_DIR = Path(__file__).parent
csv_path = BASE_DIR / "e1-leonardo.csv"
data = pd.read_csv(csv_path, header=0, index_col=0, delimiter=';')
data.info()

X = data.drop(columns="taxaacumulo")
y = data["taxaacumulo"]

print(X.shape)
print(y.shape)
n_train = int(0.8 * len(X))
X_train = X[:n_train]
X_test = X[n_train:]

y_train = y[:n_train]
y_test = y[n_train:]

print('X_train:', X_train.shape)
print('X_test:', X_test.shape)
print('y_train:', y_train.shape)
print('y_test:', y_test.shape)

# ── PASSO 4: Normalização (sem vazamento de dados) ───────────────────────────
scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()

X_train_scaled = scaler_x.fit_transform(X_train)
X_test_scaled = scaler_x.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1))

print("Formato do X_train escalado:", X_train_scaled.shape)
print("Formato do y_train escalado:", y_train_scaled.shape)

# ── PASSO 6: Construção e Compilação do Modelo ──────────────────────────────
def build_model():
    model = Sequential([
        Input(shape=[X_train_scaled.shape[1]]),
        Dense(2, activation="relu"),
        Dense(2, activation="relu"),
        Dense(1, activation="relu")
    ])

    optimizer = keras.optimizers.Adam(learning_rate=0.001)

    model.compile(
        loss='mean_squared_error',
        optimizer=optimizer,
        metrics=['mae']
    )

    return model
model = build_model()
print("\nResumo da Arquitetura do Modelo:")
model.summary()

# ── PASSO 7: Treinamento do Modelo (Fit) ──────────────────────────────────

EPOCHS = 150
BATCH_SIZE = 8

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True
)

print("\nA iniciar o treino do modelo...")
history = model.fit(
    X_train_scaled,
    y_train_scaled,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test_scaled, y_test_scaled),
    callbacks=[early_stop],
    verbose=1
)
print(f"\nTreinamento interrompido/concluído após {len(history.history['loss'])} época(s).")

# ── Curva de Loss (evolução do treinamento) ──────────────────────────────────
plt.figure(figsize=(6, 5))
plt.plot(history.history['loss'], label='Treino')
plt.plot(history.history['val_loss'], label='Validação')
plt.xlabel('Época')
plt.ylabel('Loss (MSE)')
plt.title('Evolução do treinamento')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig('curva_treino.png')
plt.show()

# ── PASSO 8: Predições, Desnormalização e Avaliação ──────────────────────────
y_pred_test_scaled = model.predict(X_test_scaled)
y_pred_test = scaler_y.inverse_transform(y_pred_test_scaled)
y_test_real = scaler_y.inverse_transform(y_test_scaled)
corr_test = np.corrcoef(y_pred_test.ravel(), y_test_real.ravel())[0, 1]
mae_test_real = np.mean(np.abs(y_pred_test - y_test_real))
print("\n--- RESULTADOS NO CONJUNTO DE TESTE ---")
print(f"Coeficiente de Correlação (R): {corr_test:.4f}")
print(f"Erro Médio Absoluto (MAE Real): {mae_test_real:.2f} kg MS/ha/dia")
plt.figure(figsize=(6, 5))
plt.scatter(y_test_real, y_pred_test, color='blue', alpha=0.7, label='Amostras de Teste')
lims = [min(y_test_real.min(), y_pred_test.min()), max(y_test_real.max(), y_pred_test.max())]
plt.plot(lims, lims, color='red', linestyle='--', label='Ideal (R=1.0)')
plt.xlabel('Taxa Real (kg MS/ha/dia)')
plt.ylabel('Taxa Prevista pelo MLP (kg MS/ha/dia)')
plt.title(f'Teste: Real vs Previsto (R = {corr_test:.2f})')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig('mlp_teste_resultados.png')
plt.show()