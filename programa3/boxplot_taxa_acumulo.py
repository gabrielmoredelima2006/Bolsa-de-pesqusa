
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PASTA_PROJETO = Path(__file__).resolve().parent

ARQUIVO_SAMPLES = PASTA_PROJETO / "dataset_intervalos.csv"
ARQUIVO_MEDIAS = PASTA_PROJETO / "dados_media_potreiro.csv"

PASTA_SAIDA = PASTA_PROJETO / "graficos_taxa_acumulo"
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)


def ler_csv(caminho):
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    df = pd.read_csv(caminho, sep=";")
    df.columns = df.columns.str.strip()
    return df


# 1. Leitura dos arquivos
print("Lendo os arquivos CSV...")

samples = ler_csv(ARQUIVO_SAMPLES)
medias = ler_csv(ARQUIVO_MEDIAS)

colunas_obrigatorias = {"Potreiro", "data", "taxaacumulo"}

for nome, df in [
    ("dataset_intervalos.csv", samples),
    ("dados_media_potreiro.csv", medias)
]:
    faltantes = colunas_obrigatorias - set(df.columns)

    if faltantes:
        raise ValueError(
            f"Colunas ausentes em {nome}: {faltantes}"
        )


# 2. Preparação dos dados
for df in [samples, medias]:
    df["Potreiro"] = df["Potreiro"].astype("string").str.strip()

    df["data"] = pd.to_datetime(
        df["data"],
        errors="coerce"
    )

    df["taxaacumulo"] = pd.to_numeric(
        df["taxaacumulo"].astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )

samples = samples.dropna(
    subset=["Potreiro", "data", "taxaacumulo"]
)

medias = medias.dropna(
    subset=["Potreiro", "data", "taxaacumulo"]
)

if samples.empty:
    raise ValueError("Não existem dados válidos para gerar os gráficos.")


# 3. Calcula a média por potreiro e data
media_por_potreiro_data = (
    medias.groupby(["Potreiro", "data"])["taxaacumulo"]
    .mean()
    .to_dict()
)


# 4. Identifica os potreiros
potreiros = sorted(samples["Potreiro"].unique())

print(f"\nPotreiros encontrados: {len(potreiros)}")
print(f"Quantidade de registros: {len(samples)}")
print("\nGerando gráficos...\n")


# 5. Gera um box plot individual para cada potreiro
for potreiro in potreiros:

    dados_potreiro = samples[
        samples["Potreiro"] == potreiro
    ].copy()

    datas = sorted(dados_potreiro["data"].unique())

    # Primeira data de coleta encontrada para esse potreiro.
    # Essa data será o dia zero do eixo X.
    data_inicial = pd.Timestamp(datas[0])

    distribuicoes = []
    valores_medios = []
    posicoes_dias = []

    for data in datas:

        grupo = dados_potreiro[
            dados_potreiro["data"] == data
        ]

        valores = grupo["taxaacumulo"].dropna().to_numpy()

        if len(valores) == 0:
            continue

        distribuicoes.append(valores)

        # Calcula quantos dias passaram desde a primeira coleta.
        dias_decorridos = (
            pd.Timestamp(data) - data_inicial
        ).days

        posicoes_dias.append(dias_decorridos)

        chave = (potreiro, pd.Timestamp(data))

        # Utiliza a média já calculada por potreiro/data.
        # Se não encontrar, calcula a média dos samples.
        media = media_por_potreiro_data.get(
            chave,
            float(np.mean(valores))
        )

        valores_medios.append(media)

    if not distribuicoes:
        print(f"{potreiro}: nenhum dado disponível.")
        continue

    # Posições reais no eixo X, em dias.
    posicoes = np.array(posicoes_dias, dtype=float)

    # Define a largura das caixas em dias, considerando
    # o menor intervalo entre duas coletas consecutivas.
    if len(posicoes) > 1:
        diferencas = np.diff(np.sort(posicoes))
        espacamento_minimo = diferencas[diferencas > 0].min()

        largura_caixa = min(
            14.0,
            espacamento_minimo * 0.65
        )
    else:
        largura_caixa = 7.0

    largura_figura = max(
        10,
        min(24, 1.15 * len(distribuicoes) + 4)
    )

    fig, ax = plt.subplots(
        figsize=(largura_figura, 7)
    )

    # Box plot posicionado de acordo com os dias decorridos.
    ax.boxplot(
        distribuicoes,
        positions=posicoes,
        widths=largura_caixa,
        showfliers=True
    )

    # Representa a média do potreiro em cada data.
    ax.plot(
        posicoes,
        valores_medios,
        marker="D",
        linestyle="None",
        label="Média do potreiro"
    )

    ax.set_title(
        f"Dispersão da taxa de acúmulo - Potreiro {potreiro}"
    )

    ax.set_xlabel(
        "Dias desde a primeira coleta"
    )

    ax.set_ylabel("Taxa de acúmulo (Kg MS/ha/dia)")

    # Mostra os dias decorridos no eixo X.
    ax.set_xticks(posicoes)

    ax.set_xticklabels(
        [str(int(dia)) for dia in posicoes]
    )

    # Mantém a primeira caixa (dia zero) completamente visível.
    ax.set_xlim(
        posicoes.min() - largura_caixa * 0.7,
        posicoes.max() + largura_caixa * 0.7
    )

    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    nome_seguro = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        str(potreiro)
    ).strip("_")

    caminho_imagem = (
        PASTA_SAIDA / f"boxplot_taxa_acumulo_{nome_seguro}.png"
    )

    fig.savefig(
        caminho_imagem,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"{potreiro}: gráfico salvo em {caminho_imagem.name}"
    )


# 6. Calcula estatísticas de dispersão por potreiro e data
estatisticas = (
    samples.groupby(["Potreiro", "data"])["taxaacumulo"]
    .agg(
        n_samples="count",
        media="mean",
        mediana="median",
        desvio_padrao="std",
        variancia="var",
        minimo="min",
        q1=lambda x: x.quantile(0.25),
        q3=lambda x: x.quantile(0.75),
        maximo="max"
    )
    .reset_index()
)

estatisticas["IQR"] = (
    estatisticas["q3"] - estatisticas["q1"]
)

estatisticas["data"] = (
    estatisticas["data"].dt.strftime("%Y-%m-%d")
)

arquivo_estatisticas = (
    PASTA_PROJETO /
    "estatisticas_dispersao_taxa_acumulo_por_potreiro_data.csv"
)

estatisticas.to_csv(
    arquivo_estatisticas,
    sep=";",
    index=False,
    decimal=","
)


# 7. Resumo da execução
print("\nProcessamento concluído!")
print(f"Gráficos salvos em: {PASTA_SAIDA}")
print(f"Estatísticas salvas em: {arquivo_estatisticas}")
print(f"Total de potreiros processados: {len(potreiros)}")
