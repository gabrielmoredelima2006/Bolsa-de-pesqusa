from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import keras
from keras.callbacks import EarlyStopping
from keras.layers import Dense, Dropout, Input
from keras.models import Sequential

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MinMaxScaler

# ── REPRODUTIBILIDADE ────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
keras.utils.set_random_seed(SEED)

BASE_DIR = Path(__file__).parent
csv_path = BASE_DIR / "Complete_data.csv"

# ── PASSO 1: CARREGAMENTO DOS DADOS ──────────────────────────────────────────
data = pd.read_csv(csv_path, header=0, index_col=0)
data.index = pd.to_datetime(data.index)
print("Informações do DataFrame:")
data.info()

# ── PASSO 2: SELEÇÃO DINÂMICA DE VARIÁVEIS DE ENTRADA ────────────────────────
y = data["Kg MS/ha"].copy()
groups = data["Sample"].copy()

# Colunas e padrões proibidos que não entram em X (para evitar data leakage)
colunas_proibidas = [
    "Kg MS/ha",     # Variável-alvo
    "Kg MV/ha",     # Massa verde
    "PMC (%)",      # Percentual de Matéria Seca (laboratório)
    "PB (g/100g)",  # Proteína Bruta (laboratório)
    "NDF (g/100g)", # Fibra em Detergente Neutro (laboratório)
    "Sample",       # Identificador do grupo
    "Date",         # Data
]

colunas_entrada = []

for col in data.columns:
    # Exclui colunas da lista direta
    if col in colunas_proibidas:
        continue
    
    # Exclui transformações de BoxCox
    if "BoxCox" in col:
        continue
        
    # Exclui dados de satélite não corrigidos/brutos (TOA, RAW e colunas de nome de imagem)
    if "_TOA_" in col or "_RAW_" in col or col == "MODIS" or col.startswith("Landsat") or col.startswith("Sentinel"):
        continue
        
    # Exclui colunas do tipo texto/object
    if data[col].dtype == "object":
        continue
        
    colunas_entrada.append(col)

X = data[colunas_entrada].copy()

print(f"\nQuantidade de variáveis de entrada selecionadas em X: {X.shape[1]}")
print(f"Formato de X: {X.shape}")
print(f"Formato de y: {y.shape}")

# ── PASSO 3: TRATAMENTO DE VALORES AUSENTES/INFINITOS ────────────────────────
X = X.replace([np.inf, -np.inf], np.nan)
y = y.replace([np.inf, -np.inf], np.nan)

dados_validos = X.notna().all(axis=1) & y.notna() & groups.notna()

X = X.loc[dados_validos]
y = y.loc[dados_validos]
groups = groups.loc[dados_validos]

# ── PASSO 4: SEPARAÇÃO DE TREINO E TESTE POR GRUPO (SAMPLE) ──────────────────
separador_teste = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
idx_train, idx_test = next(separador_teste.split(X, y, groups))

X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
y_train, y_test = y.iloc[idx_train], y.iloc[idx_test]
groups_train = groups.iloc[idx_train]
groups_test = groups.iloc[idx_test]

# ── PASSO 5: SEPARAÇÃO DE VALIDAÇÃO INTERNA POR GRUPO ────────────────────────
separador_val = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
idx_fit, idx_val = next(separador_val.split(X_train, y_train, groups_train))

X_fit, X_val = X_train.iloc[idx_fit], X_train.iloc[idx_val]
y_fit, y_val = y_train.iloc[idx_fit], y_train.iloc[idx_val]
groups_fit = groups_train.iloc[idx_fit]
groups_val = groups_train.iloc[idx_val]

print(
    f"\nAmostras  -> Ajuste: {len(X_fit)} | Validação: {len(X_val)} | Teste: {len(X_test)}"
)
print(
    f"Grupos    -> Ajuste: {groups_fit.nunique()} | Validação: {groups_val.nunique()} | Teste: {groups_test.nunique()}"
)

# Validação metodológica de independência dos grupos
assert set(groups_fit).isdisjoint(groups_val)
assert set(groups_fit).isdisjoint(groups_test)
assert set(groups_val).isdisjoint(groups_test)

# ── PASSO 6: NORMALIZAÇÃO (FIT APENAS NO CONJUNTO DE AJUSTE) ─────────────────
scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()

X_fit_scaled = scaler_x.fit_transform(X_fit)
X_val_scaled = scaler_x.transform(X_val)
X_test_scaled = scaler_x.transform(X_test)

y_fit_scaled = scaler_y.fit_transform(y_fit.values.reshape(-1, 1))
y_val_scaled = scaler_y.transform(y_val.values.reshape(-1, 1))

print(f"\nFormato do X_fit escalado: {X_fit_scaled.shape}")
print(f"Formato do y_fit escalado: {y_fit_scaled.shape}")

# ── PASSO 7: CONSTRUÇÃO E COMPILAÇÃO DO MODELO ───────────────────────────────
def build_model():
    model = Sequential([
        Input(shape=(X_fit_scaled.shape[1],)),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="linear"),
    ])

    optimizer = keras.optimizers.Adam(learning_rate=0.001)

    model.compile(loss="mean_squared_error", optimizer=optimizer, metrics=["mae"])

    return model

model = build_model()
print("\nResumo da Arquitetura do Modelo:")
model.summary()

# ── PASSO 8: TREINAMENTO DO MODELO COM EARLY STOPPING ────────────────────────
EPOCHS = 150
BATCH_SIZE = 16

early_stop = EarlyStopping(
    monitor="val_loss", patience=20, restore_best_weights=True
)

print("\nA iniciar o treino do modelo...")
history = model.fit(
    X_fit_scaled,
    y_fit_scaled,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val_scaled, y_val_scaled),
    callbacks=[early_stop],
    verbose=1,
)

print(
    f"\nTreinamento concluído/interrompido após {len(history.history['loss'])} época(s)."
)

# ── CURVA DE LOSS ─────────────────────────────────────────────────────────────
plt.figure(figsize=(6, 5))
plt.plot(history.history["loss"], label="Treino")
plt.plot(history.history["val_loss"], label="Validação")
plt.xlabel("Época")
plt.ylabel("Loss (MSE)")
plt.title("Evolução do treinamento - MLP")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(BASE_DIR / "curva_treino.png", dpi=300)
plt.show()

# ── PASSO 9: PREDIÇÕES, DESNORMALIZAÇÃO E AVALIAÇÃO NO TESTE ─────────────────
y_pred_scaled = model.predict(X_test_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled).ravel()
y_test_real = y_test.values

mae_test = mean_absolute_error(y_test_real, y_pred)
rmse_test = np.sqrt(mean_squared_error(y_test_real, y_pred))
r2_test = r2_score(y_test_real, y_pred)

print("\n--- RESULTADOS NO CONJUNTO DE TESTE ---")
print(f"Erro Médio Absoluto (MAE Real): {mae_test:.2f} kg MS/ha")
print(f"Raiz do Erro Quadrático Médio (RMSE): {rmse_test:.2f} kg MS/ha")
print(f"Coeficiente de Determinação (R²): {r2_test:.4f}")

# ── GRÁFICO REAL VS PREVISTO ──────────────────────────────────────────────────
plt.figure(figsize=(6, 5))
plt.scatter(
    y_test_real, y_pred, color="blue", alpha=0.7, label="Amostras de Teste"
)

lims = [
    min(y_test_real.min(), y_pred.min()),
    max(y_test_real.max(), y_pred.max()),
]
plt.plot(
    lims,
    lims,
    color="red",
    linestyle="--",
    label=f"Ideal (R² = {r2_test:.2f})",
)

plt.xlabel("Massa de Matéria Seca Real (kg MS/ha)")
plt.ylabel("Massa de Matéria Seca Prevista (kg MS/ha)")
plt.title(f"Teste: Real vs Previsto (R² = {r2_test:.3f})")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(BASE_DIR / "mlp_teste_resultados.png", dpi=300)
plt.show()

# ── SALVAR PREVISÕES EM CSV ───────────────────────────────────────────────────
pd.DataFrame(
    {"Kg MS/ha Real": y_test_real, "Kg MS/ha Previsto": y_pred},
    index=y_test.index,
).to_csv(BASE_DIR / "previsoes_mlp_massa_seca.csv", index_label="Data")

print("\nGráficos e previsões salvos com sucesso no diretório do projeto.")