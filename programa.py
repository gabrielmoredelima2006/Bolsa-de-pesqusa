from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import keras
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

# ── PASSO 2: SELEÇÃO DE VARIÁVEIS ────────────────────────────────────────────
y = data["Kg MS/ha"]
groups = data["Sample"]

variaveis_contexto = ["DOY", "Lat", "Long"]

bandas_landsat = [
    "L8_SR_1_B1 (0.435-0.451 μm)",
    "L8_SR_1_B2 (0.452-0.512 μm)",
    "L8_SR_1_B3 (0.533-0.590 μm)",
    "L8_SR_1_B4 (0.636-0.673 μm)",
    "L8_SR_1_B5 (0.851-0.879 μm)",
    "L8_SR_1_B6 (1.566-1.651 μm)",
    "L8_SR_1_B7 (2.107-2.294 μm)",
]

bandas_sentinel2 = [c for c in data.columns if c.startswith("S2_SR_")]
bandas_sentinel3 = [c for c in data.columns if c.startswith("S3_")]
bandas_modis = ["MS_NDVI", "MS_EVI"]

variaveis_meteorologicas = [
    "TEMP_MAX (ºC)",
    "TEMP_MIN (ºC)",
    "RAD_SOL (MJ/m²)",
    "RAIN (mm)",
    "WIND_SPD (km/h)",
    "EVAPOT (mm)",
    "PRES_ATM (hPa)",
    "HUM_REL (%)",
]

colunas = (
    variaveis_contexto
    + bandas_landsat
    + bandas_sentinel2
    + bandas_sentinel3
    + bandas_modis
    + variaveis_meteorologicas
)

X = data[colunas].copy()

print(f"\nQuantidade de variáveis de entrada: {X.shape[1]}")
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
        Dropout(0.1),
        Dense(16, activation="relu"),
        Dropout(0.1),
        Dense(1, activation="linear"),
    ])

    optimizer = keras.optimizers.Adam(learning_rate=0.001)

    model.compile(loss="mean_squared_error", optimizer=optimizer, metrics=["mae"])

    return model


model = build_model()
print("\nResumo da Arquitetura do Modelo:")
model.summary()

# ── PASSO 8: TREINAMENTO DO MODELO (SEM EARLY STOPPING) ───────────────────────
EPOCHS = 500
BATCH_SIZE = 16

print(f"\nIniciando o treinamento do modelo por {EPOCHS} épocas fixas...")
history = model.fit(
    X_fit_scaled,
    y_fit_scaled,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val_scaled, y_val_scaled),
    verbose=1,
)

print(f"\nTreinamento concluído após {EPOCHS} épocas.")

# ── CURVA DE LOSS ─────────────────────────────────────────────────────────────
plt.figure(figsize=(6, 5))
plt.plot(history.history["loss"], label="Treino")
plt.plot(history.history["val_loss"], label="Validação")
plt.xlabel("Época")
plt.ylabel("Loss (MSE)")
plt.title(f"Evolução do treinamento - MLP ({EPOCHS} Épocas)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(BASE_DIR / "curva_treino.png", dpi=300)
plt.show()

# ── PASSO 9: PREDIÇÕES E DESNORMALIZAÇÃO ──────────────────────────────────────
y_pred_scaled = model.predict(X_test_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled).ravel()
y_test_real = y_test.values

# ── PASSO 10: CÁLCULO DAS MÉTRICAS PADRÃO E AVANÇADAS ─────────────────────────
mae_test = mean_absolute_error(y_test_real, y_pred)
rmse_test = np.sqrt(mean_squared_error(y_test_real, y_pred))
r2_test = r2_score(y_test_real, y_pred)

residuos = y_test_real - y_pred
media_real = np.mean(y_test_real)

# rRMSE: RMSE Relativo (%)
rrmse = (rmse_test / media_real) * 100

# MBE: Erro Médio de Viés
mbe = np.mean(y_pred - y_test_real)

# CCC: Coeficiente de Concordância de Lin
cov_xy = np.cov(y_test_real, y_pred)[0, 1]
var_x = np.var(y_test_real)
var_y = np.var(y_pred)
media_x = np.mean(y_test_real)
media_y = np.mean(y_pred)
ccc = (2 * cov_xy) / (var_x + var_y + (media_x - media_y) ** 2)

print("\n==================================================")
print("--- RELATÓRIO DE AVALIAÇÃO NO CONJUNTO DE TESTE ---")
print("==================================================")
print(f"R² (Coef. de Determinação):  {r2_test:.4f}")
print(f"MAE (Erro Médio Absoluto):   {mae_test:.2f} kg MS/ha")
print(f"RMSE (Raiz do Erro Quad.):   {rmse_test:.2f} kg MS/ha")
print(f"rRMSE (RMSE Relativo):       {rrmse:.2f}%")
print(f"MBE (Erro Médio de Viés):    {mbe:.2f} kg MS/ha")
print(f"CCC (Concordância de Lin):   {ccc:.4f}")
print("==================================================\n")

# ── PASSO 11: PAINEL DIAGNÓSTICO COMPLETO (2x2) ──────────────────────────────
fig, axs = plt.subplots(2, 2, figsize=(12, 10))

# Fig A: Real vs Previsto
axs[0, 0].scatter(y_test_real, y_pred, color="blue", alpha=0.6, edgecolors="k")
lims = [
    min(y_test_real.min(), y_pred.min()),
    max(y_test_real.max(), y_pred.max()),
]
axs[0, 0].plot(
    lims, lims, color="red", linestyle="--", label=f"Ideal (R² = {r2_test:.2f})"
)
axs[0, 0].set_xlabel("Massa de Matéria Seca Real (kg MS/ha)")
axs[0, 0].set_ylabel("Massa de Matéria Seca Prevista (kg MS/ha)")
axs[0, 0].set_title("A. Ajuste Real vs Previsto")
axs[0, 0].legend()
axs[0, 0].grid(True, linestyle=":", alpha=0.6)

# Fig B: Resíduos vs Valores Reais (Heteroscedasticidade)
axs[0, 1].scatter(
    y_test_real, residuos, color="darkorange", alpha=0.6, edgecolors="k"
)
axs[0, 1].axhline(y=0, color="red", linestyle="--")
axs[0, 1].set_xlabel("Massa de Matéria Seca Real (kg MS/ha)")
axs[0, 1].set_ylabel("Resíduo: Real - Previsto (kg MS/ha)")
axs[0, 1].set_title("B. Análise de Resíduos (Heteroscedasticidade)")
axs[0, 1].grid(True, linestyle=":", alpha=0.6)

# Fig C: Distribuição dos Erros (Histograma + KDE)
sns.histplot(
    residuos, kde=True, ax=axs[1, 0], color="teal", bins=20, stat="density"
)
axs[1, 0].axvline(x=0, color="red", linestyle="--")
axs[1, 0].set_xlabel("Erro de Previsão (kg MS/ha)")
axs[1, 0].set_ylabel("Densidade")
axs[1, 0].set_title("C. Distribuição dos Erros (Viés Central)")
axs[1, 0].grid(True, linestyle=":", alpha=0.6)

# Fig D: Boxplot por Faixas de Produtividade
faixas = pd.cut(
    y_test_real,
    bins=[0, 1500, 3000, 5000, 12000],
    labels=["0-1.5k", "1.5k-3k", "3k-5k", ">5k"],
)
df_erros = pd.DataFrame(
    {"Faixa": faixas, "Erro Absoluto": np.abs(residuos)}
).dropna()
sns.boxplot(
    x="Faixa",
    y="Erro Absoluto",
    data=df_erros,
    ax=axs[1, 1],
    palette="Blues_d",
)
axs[1, 1].set_xlabel("Faixa de Biomassa Real (kg MS/ha)")
axs[1, 1].set_ylabel("Erro Absoluto (kg MS/ha)")
axs[1, 1].set_title("D. Erro Absoluto por Classe de Produtividade")
axs[1, 1].grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig(BASE_DIR / "painel_diagnostico_completo.png", dpi=300)
plt.show()

# ── PASSO 12: SALVAR PREVISÕES EM CSV ─────────────────────────────────────────
pd.DataFrame(
    {"Kg MS/ha Real": y_test_real, "Kg MS/ha Previsto": y_pred},
    index=y_test.index,
).to_csv(BASE_DIR / "previsoes_mlp_massa_seca.csv", index_label="Data")

print("\nGráficos e arquivo de previsões salvos com sucesso no diretório do projeto.")