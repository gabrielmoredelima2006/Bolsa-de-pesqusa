from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import keras
from keras.layers import Dense, Dropout, Input, GRU, LSTM
from keras.models import Sequential
import keras_tuner as kt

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
    if col in colunas_proibidas:
        continue
    if "BoxCox" in col:
        continue
    if "_TOA_" in col or "_RAW_" in col or col == "MODIS" or col.startswith("Landsat") or col.startswith("Sentinel"):
        continue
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

print(f"\nAmostras  -> Ajuste: {len(X_fit)} | Validação: {len(X_val)} | Teste: {len(X_test)}")
print(f"Grupos    -> Ajuste: {groups_fit.nunique()} | Validação: {groups_val.nunique()} | Teste: {groups_test.nunique()}")

assert set(groups_fit).isdisjoint(groups_val)
assert set(groups_fit).isdisjoint(groups_test)
assert set(groups_val).isdisjoint(groups_test)

# ── PASSO 6: NORMALIZAÇÃO E REDIMENSIONAMENTO 3D PARA RECORRENTES (GRU/LSTM) ──
scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()

X_fit_scaled = scaler_x.fit_transform(X_fit)
X_val_scaled = scaler_x.transform(X_val)
X_test_scaled = scaler_x.transform(X_test)

y_fit_scaled = scaler_y.fit_transform(y_fit.values.reshape(-1, 1))
y_val_scaled = scaler_y.transform(y_val.values.reshape(-1, 1))

# Reshape tridimensional exigido por GRU/LSTM: (amostras, timesteps=1, características)
X_fit_3d = X_fit_scaled.reshape((X_fit_scaled.shape[0], 1, X_fit_scaled.shape[1]))
X_val_3d = X_val_scaled.reshape((X_val_scaled.shape[0], 1, X_val_scaled.shape[1]))
X_test_3d = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

print(f"\nFormato 3D do X_fit (para GRU/LSTM): {X_fit_3d.shape}")
print(f"Formato do y_fit escalado: {y_fit_scaled.shape}")

# ── PASSO 7: DEFINIÇÃO DA ARQUITETURA GRU/LSTM COM KERAS TUNER ───────────────
def build_recurrent_model_kt(hp):
    model = Sequential()
    model.add(Input(shape=(X_fit_3d.shape[1], X_fit_3d.shape[2])))

    # Escolha entre tipo de camada recorrente: GRU ou LSTM
    cell_type = hp.Choice("cell_type", values=["gru", "lstm"], default="gru")
    
    # Hiperparâmetros da 1ª Camada Recorrente (return_sequences=True)
    units_1 = hp.Int("units_1", min_value=15, max_value=128, step=15, default=30)
    activation_1 = hp.Choice("activation_1", values=["tanh", "relu"], default="tanh")
    
    if cell_type == "gru":
        model.add(GRU(units_1, activation=activation_1, return_sequences=True, kernel_initializer="normal"))
    else:
        model.add(LSTM(units_1, activation=activation_1, return_sequences=True, kernel_initializer="normal"))

    # Dropout 1
    dropout_1 = hp.Float("dropout_1", min_value=0.0, max_value=0.4, step=0.1, default=0.1)
    if dropout_1 > 0:
        model.add(Dropout(dropout_1))

    # Hiperparâmetros da 2ª Camada Recorrente (return_sequences=False)
    units_2 = hp.Int("units_2", min_value=10, max_value=64, step=10, default=15)
    activation_2 = hp.Choice("activation_2", values=["tanh", "relu"], default="tanh")

    if cell_type == "gru":
        model.add(GRU(units_2, activation=activation_2, return_sequences=False, kernel_initializer="normal"))
    else:
        model.add(LSTM(units_2, activation=activation_2, return_sequences=False, kernel_initializer="normal"))

    # Dropout 2
    dropout_2 = hp.Float("dropout_2", min_value=0.0, max_value=0.4, step=0.1, default=0.1)
    if dropout_2 > 0:
        model.add(Dropout(dropout_2))

    # Camada de Saída (Regressão)
    model.add(Dense(1, activation="linear", kernel_initializer="normal"))

    # Otimizador e Taxa de Aprendizado
    lr = hp.Float("learning_rate", min_value=1e-4, max_value=1e-2, sampling="log", default=0.001)
    optimizer_name = hp.Choice("optimizer", values=["adam", "rmsprop"], default="adam")

    if optimizer_name == "adam":
        optimizer = keras.optimizers.Adam(learning_rate=lr)
    else:
        optimizer = keras.optimizers.RMSprop(learning_rate=lr)

    model.compile(loss="mean_squared_error", optimizer=optimizer, metrics=["mae"])
    return model

# ── PASSO 8: BUSCA DE HIPERPARÂMETROS COM KERAS TUNER ─────────────────────────
kt_dir = BASE_DIR / "kt_recurrent_search"

tuner = kt.RandomSearch(
    hypermodel=build_recurrent_model_kt,
    objective="val_loss",
    max_trials=10,
    executions_per_trial=2,
    directory=str(kt_dir),
    project_name="recurrent_pasture_biomass",
    overwrite=True,
    seed=SEED,
)

print("\n--- RESUMO DO ESPAÇO DE BUSCA (KERAS TUNER) ---")
tuner.search_space_summary()

print("\nIniciando a busca de hiperparâmetros para arquitetura GRU/LSTM...")
tuner.search(
    X_fit_3d,
    y_fit_scaled,
    epochs=100,
    batch_size=16,
    validation_data=(X_val_3d, y_val_scaled),
    verbose=1,
)

# Resumo dos melhores hiperparâmetros
print("\n--- MELHORES HIPERPARÂMETROS ENCONTRADOS ---")
tuner.results_summary(num_trials=1)

# Resgata o modelo ideal
best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
model = tuner.hypermodel.build(best_hps)

# ── PASSO 9: TREINAMENTO FINAL COM O MELHOR MODELO RECORRENTE ─────────────────
EPOCHS = 500
BATCH_SIZE = 16

print(f"\nIniciando treinamento final do melhor modelo recorrente por {EPOCHS} épocas...")
history = model.fit(
    X_fit_3d,
    y_fit_scaled,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val_3d, y_val_scaled),
    verbose=1,
)

# ── CURVA DE LOSS ─────────────────────────────────────────────────────────────
plt.figure(figsize=(6, 5))
plt.plot(history.history["loss"], label="Treino")
plt.plot(history.history["val_loss"], label="Validação")
plt.xlabel("Época")
plt.ylabel("Loss (MSE)")
plt.title(f"Evolução do Treinamento - Recorrente (GRU/LSTM) + KT ({EPOCHS} Épocas)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(BASE_DIR / "curva_treino_recorrente_kt.png", dpi=300)
plt.show()

# ── PASSO 10: PREDIÇÕES E DESNORMALIZAÇÃO ─────────────────────────────────────
y_pred_scaled = model.predict(X_test_3d)
y_pred = scaler_y.inverse_transform(y_pred_scaled).ravel()
y_test_real = y_test.values

# ── PASSO 11: CÁLCULO DAS MÉTRICAS PADRÃO E AVANÇADAS ────────────────────────
mae_test = mean_absolute_error(y_test_real, y_pred)
rmse_test = np.sqrt(mean_squared_error(y_test_real, y_pred))
r2_test = r2_score(y_test_real, y_pred)

residuos = y_test_real - y_pred
media_real = np.mean(y_test_real)

rrmse = (rmse_test / media_real) * 100
mbe = np.mean(y_pred - y_test_real)

cov_xy = np.cov(y_test_real, y_pred)[0, 1]
var_x = np.var(y_test_real)
var_y = np.var(y_pred)
media_x = np.mean(y_test_real)
media_y = np.mean(y_pred)
ccc = (2 * cov_xy) / (var_x + var_y + (media_x - media_y) ** 2)

print("\n==================================================")
print("--- RELATÓRIO DE AVALIAÇÃO NO TESTE (RECORRENTE + KT) ---")
print("==================================================")
print(f"R² (Coef. de Determinação):  {r2_test:.4f}")
print(f"MAE (Erro Médio Absoluto):   {mae_test:.2f} kg MS/ha")
print(f"RMSE (Raiz do Erro Quad.):   {rmse_test:.2f} kg MS/ha")
print(f"rRMSE (RMSE Relativo):       {rrmse:.2f}%")
print(f"MBE (Erro Médio de Viés):    {mbe:.2f} kg MS/ha")
print(f"CCC (Concordância de Lin):   {ccc:.4f}")
print("==================================================\n")

# ── PASSO 12: PAINEL DIAGNÓSTICO COMPLETO (2x2) ──────────────────────────────
fig, axs = plt.subplots(2, 2, figsize=(12, 10))

# Fig A: Real vs Previsto
axs[0, 0].scatter(y_test_real, y_pred, color="blue", alpha=0.6, edgecolors="k")
lims = [min(y_test_real.min(), y_pred.min()), max(y_test_real.max(), y_pred.max())]
axs[0, 0].plot(lims, lims, color="red", linestyle="--", label=f"Ideal (R² = {r2_test:.2f})")
axs[0, 0].set_xlabel("Massa de Matéria Seca Real (kg MS/ha)")
axs[0, 0].set_ylabel("Massa de Matéria Seca Prevista (kg MS/ha)")
axs[0, 0].set_title("A. Ajuste Real vs Previsto")
axs[0, 0].legend()
axs[0, 0].grid(True, linestyle=":", alpha=0.6)

# Fig B: Resíduos vs Valores Reais
axs[0, 1].scatter(y_test_real, residuos, color="darkorange", alpha=0.6, edgecolors="k")
axs[0, 1].axhline(y=0, color="red", linestyle="--")
axs[0, 1].set_xlabel("Massa de Matéria Seca Real (kg MS/ha)")
axs[0, 1].set_ylabel("Resíduo: Real - Previsto (kg MS/ha)")
axs[0, 1].set_title("B. Análise de Resíduos (Heteroscedasticidade)")
axs[0, 1].grid(True, linestyle=":", alpha=0.6)

# Fig C: Distribuição dos Erros
sns.histplot(residuos, kde=True, ax=axs[1, 0], color="teal", bins=20, stat="density")
axs[1, 0].axvline(x=0, color="red", linestyle="--")
axs[1, 0].set_xlabel("Erro de Previsão (kg MS/ha)")
axs[1, 0].set_ylabel("Densidade")
axs[1, 0].set_title("C. Distribuição dos Erros (Viés Central)")
axs[1, 0].grid(True, linestyle=":", alpha=0.6)

# Fig D: Boxplot por Faixas de Produtividade
faixas = pd.cut(y_test_real, bins=[0, 1500, 3000, 5000, 12000], labels=["0-1.5k", "1.5k-3k", "3k-5k", ">5k"])
df_erros = pd.DataFrame({"Faixa": faixas, "Erro Absoluto": np.abs(residuos)}).dropna()
sns.boxplot(x="Faixa", y="Erro Absoluto", data=df_erros, ax=axs[1, 1], palette="Blues_d")
axs[1, 1].set_xlabel("Faixa de Biomassa Real (kg MS/ha)")
axs[1, 1].set_ylabel("Erro Absoluto (kg MS/ha)")
axs[1, 1].set_title("D. Erro Absoluto por Classe de Produtividade")
axs[1, 1].grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig(BASE_DIR / "painel_diagnostico_recorrente_kt.png", dpi=300)
plt.show()

# ── PASSO 13: SALVAR PREVISÕES EM CSV ─────────────────────────────────────────
pd.DataFrame(
    {"Kg MS/ha Real": y_test_real, "Kg MS/ha Previsto": y_pred},
    index=y_test.index,
).to_csv(BASE_DIR / "previsoes_recorrente_kt_massa_seca.csv", index_label="Data")

print("\nExecução concluída com sucesso! Gráficos e previsões salvos no diretório.")