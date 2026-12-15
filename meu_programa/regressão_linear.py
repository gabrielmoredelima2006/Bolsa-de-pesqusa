import csv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.utils import plot_model
from sklearn.preprocessing import MinMaxScaler

# ── 1. Carrega CSV ────────────────────────────────────────────────────────────
# Carregamos o dataset de biomassa corrigido
df = pd.read_csv("e1-leonardo.csv", sep=";")

# Removemos a coluna de data por ser um texto legível (não-numérica)
if "data" in df.columns:
    df = df.drop(columns=["data"])

# ── 2. Normaliza (com Data Leakage didático) ──────────────────────────────────
# Normalizamos todo o DataFrame antes de dividir o conjunto
scaler = MinMaxScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)

# ── 3. Split treino/teste (aleatório, 80/20) ──────────────────────────────────
np.random.seed(1)  # Garante reprodutibilidade nos números aleatórios
rnd = np.random.rand(len(df_scaled)) < 0.8  # Máscara booleana para 80% treino

# Conjunto de Treino
train_data = df_scaled[rnd].copy()
train_x = train_data.drop(columns=["taxaacumulo"])
train_y = train_data["taxaacumulo"]

# Conjunto de Teste
test_data = df_scaled[~rnd].copy()
test_x = test_data.drop(columns=["taxaacumulo"])
test_y = test_data["taxaacumulo"]

print(f"Dimensões do Treino (Entradas): {train_x.shape}")
print(f"Dimensões do Treino (Saídas)  : {train_y.shape}")
print(f"Dimensões do Teste  (Entradas): {test_x.shape}")
print(f"Dimensões do Teste  (Saídas)  : {test_y.shape}\n")

# ── 4. build_model() ──────────────────────────────────────────────────────────
def build_model():
    model = keras.Sequential([
        # Adapta dinamicamente ao número de colunas do conjunto de treino (ex: 33)
        layers.Input(shape=[train_x.shape[1]]),
        layers.Dense(2, activation="relu"),
        layers.Dense(2, activation="relu"),
        layers.Dense(1)  # Ativação linear por defeito para regressão
    ])

    optimizer = tf.keras.optimizers.RMSprop(learning_rate=0.001)

    model.compile(
        loss="mse",
        optimizer=optimizer,
        metrics=["mse", "mae"]
    )
    return model

# ── 5. model.summary() ────────────────────────────────────────────────────────
model = build_model()
model.summary()

# ── 6. history = model.fit(...) ───────────────────────────────────────────────
EPOCHS = 200

history = model.fit(
    train_x,
    train_y,
    epochs=EPOCHS,
    verbose=1
)

# ── 7. weights = model.get_weights() ─────────────────────────────────────────
weights = model.get_weights()
print("\nPesos e biases treinados (lista numpy):")
print(weights)

# ── 8. Predições no teste + gráfico de dispersão + correlação ──────────────────
test_predictions = model.predict(test_x)

plt.figure(figsize=(6, 5))
plt.scatter(test_y, test_predictions, marker="o", c="blue")
plt.plot([-0.1, 1.1], [-0.1, 1.1], color="black", ls="--")
plt.ylabel("Predictions")
plt.xlabel("Real Values")
plt.title("Regression with MLP (Testing Set)")
plt.ylim(-0.1, 1.1)
plt.xlim(-0.1, 1.1)
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig("mlp_testing_set.png")
plt.show()

corr_test = np.corrcoef(np.transpose(test_predictions), np.transpose(test_y))[0, 1]
print("Correlation Coefficient in testing set: %.4f" % corr_test)

# ── 9. Predições no treino + gráfico de dispersão + correlação ─────────────────
train_predictions = model.predict(train_x)

plt.figure(figsize=(6, 5))
plt.scatter(train_y, train_predictions, marker="o", c="blue")
plt.plot([-0.1, 1.1], [-0.1, 1.1], color="black", ls="--")
plt.ylabel("Predictions")
plt.xlabel("Real Values")
plt.title("Regression with MLP (Training Set)")
plt.ylim(-0.1, 1.1)
plt.xlim(-0.1, 1.1)
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig("mlp_training_set.png")
plt.show()

corr_train = np.corrcoef(np.transpose(train_predictions), np.transpose(train_y))[0, 1]
print("Correlation Coefficient in training set: %.4f" % corr_train)

# ── 10. plot_model() ──────────────────────────────────────────────────────────
plot_model(
    model,
    to_file="model_architecture.png",
    show_shapes=True,
    show_layer_names=True
)
print("\nDiagrama da arquitetura guardado como 'model_architecture.png'.")