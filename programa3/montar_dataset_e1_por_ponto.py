
"""
Monta o dataset por INTERVALO, no formato do e1 (Leonardo, 2018).

Cada linha = intervalo entre duas coletas seguidas do mesmo ponto (Sample).

O clima vem do arquivo por PONTO (clima_diario.csv).

Calcula:
  - média: tmin, tmed, tmax, umidade, velocidadevento
  - soma: radiacaosolar, chuva, somatermica
  - desvio padrão (dp...) e variância (var...) de cada variável, com n-1
  - taxaacumulo: (Kg MS/ha atual - Kg MS/ha anterior) / numerodias

Uso:
    python montar_dataset_e1_por_ponto.py
    python montar_dataset_e1_por_ponto.py --exemplo AZI5

Precisa de: pip install pandas
"""

import re
import sys

import pandas as pd


ARQ_COLETAS = "Complete_data.csv"
ARQ_CLIMA = "clima_diario.csv"
ARQ_SAIDA = "dataset_intervalos.csv"


# Prefixos que formam o mesmo potreiro.
AGRUPAR = {
    "MITA": "MIT",
    "MITB": "MIT",
    "QFA": "QF",
    "QFB": "QF"
}


# ---- Escolhas ---------------------------------------------------------

VENTO = "media"

MESES_FRIOS = [11, 12, 1, 2, 3]
BASE_FRIO = 7
BASE_QUENTE = 10
ZERAR_NEGATIVOS = False


# Nome no e1 -> (coluna do clima, tipo de operação)
VARIAVEIS = {
    "tmin": ("TEMP_MIN (ºC)", "media"),
    "tmed": ("TEMP_MED (ºC)", "media"),
    "tmax": ("TEMP_MAX (ºC)", "media"),
    "umidade": ("HUM_REL (%)", "media"),

    "velocidadevento": (
        "WIND_MEAN (km/h)" if VENTO == "media"
        else "WIND_SPD (km/h)",
        "media"
    ),

    "radiacaosolar": ("RAD_SOL (MJ/m²)", "soma"),
    "chuva": ("RAIN (mm)", "soma"),
    "somatermica": ("SOMA_TERMICA_DIA", "soma"),
}


def potreiro_de(sample):
    """AZI16 -> AZI ; MITA2 -> MIT ; QFB6 -> QF."""

    prefixo = re.match(r"[A-Za-z]+", sample).group()

    return AGRUPAR.get(prefixo, prefixo)


def temperatura_base(data):
    return (
        BASE_FRIO
        if data.month in MESES_FRIOS
        else BASE_QUENTE
    )


def soma_termica_dia(clima):
    """st = (tmax + tmin)/2 - tbase, para cada dia."""

    st = (
        clima["TEMP_MAX (ºC)"] +
        clima["TEMP_MIN (ºC)"]
    ) / 2 - clima["Date"].map(temperatura_base)

    return st.clip(lower=0) if ZERAR_NEGATIVOS else st


def resumir(janela):
    """
    Resume os dias da janela:
    média ou soma, desvio padrão e variância (n-1).
    """

    valores = {}
    dps = {}
    variancias = {}

    for nome, (coluna, tipo) in VARIAVEIS.items():

        x = janela[coluna]

        valores[nome] = (
            x.mean() if tipo == "media"
            else x.sum()
        )

        dps["dp" + nome] = x.std()
        variancias["var" + nome] = x.var()

    return {
        **valores,
        **dps,
        **variancias
    }


def calcular_taxa_acumulo(massa_anterior, massa_atual, numerodias):
    """
    Calcula a taxa de acúmulo estimada:

    (massa atual - massa anterior) / número de dias.

    Retorna NaN se o intervalo for zero ou se alguma massa
    não estiver disponível.
    """

    if numerodias <= 0:
        return float("nan")

    if pd.isna(massa_anterior) or pd.isna(massa_atual):
        return float("nan")

    taxa = (
        float(massa_atual) - float(massa_anterior)
    ) / numerodias

    return taxa


def montar():

    coletas = pd.read_csv(
        ARQ_COLETAS,
        usecols=["Sample", "Date", "Kg MS/ha"],
        parse_dates=["Date"]
    )

    clima = pd.read_csv(
        ARQ_CLIMA,
        parse_dates=["Date"]
    )

    # Garante que a massa de matéria seca seja numérica.
    coletas["Kg MS/ha"] = pd.to_numeric(
        coletas["Kg MS/ha"],
        errors="coerce"
    )

    clima["SOMA_TERMICA_DIA"] = soma_termica_dia(clima)

    if coletas.duplicated(["Sample", "Date"]).any():
        print(
            "ATENÇÃO: há coletas repetidas "
            "(mesmo Sample e mesma Date) no Complete_data."
        )

    clima_por_ponto = {
        s: g.set_index("Date").sort_index()
        for s, g in clima.groupby("Sample")
    }

    linhas = []

    # Processa cada ponto individualmente.
    for sample, g in coletas.sort_values(
        ["Sample", "Date"]
    ).groupby("Sample"):

        g = g.reset_index(drop=True)

        dias = clima_por_ponto[sample]

        # A primeira coleta não forma intervalo.
        for i in range(1, len(g)):

            ant = g.loc[i - 1]
            atual = g.loc[i]

            # Janela climática inclui os dois dias de coleta.
            janela = dias.loc[
                ant["Date"]:atual["Date"]
            ]

            numerodias = (
                atual["Date"] - ant["Date"]
            ).days

            # Calcula a taxa de acúmulo estimada.
            taxa_acumulo = calcular_taxa_acumulo(
                massa_anterior=ant["Kg MS/ha"],
                massa_atual=atual["Kg MS/ha"],
                numerodias=numerodias
            )

            linha = {
                "Sample": sample,

                "Potreiro": potreiro_de(sample),

                "data_anterior": ant["Date"].date(),

                "data": atual["Date"].date(),

                "numerodias": numerodias,

                "dias_clima": len(janela),

                "fora_faixa_e1": not (
                    25 <= numerodias <= 64
                ),

                "mstotalanterior": ant["Kg MS/ha"],

                # Nova coluna: taxa de acúmulo estimada.
                "taxaacumulo": taxa_acumulo,
            }

            # Adiciona as variáveis meteorológicas.
            linha.update(resumir(janela))

            # Massa de matéria seca da coleta atual.
            linha["Kg MS/ha"] = atual["Kg MS/ha"]

            linhas.append(linha)

    return pd.DataFrame(linhas)


def exemplo(sample):
    """
    Mostra o primeiro intervalo de um ponto,
    incluindo o cálculo da taxa de acúmulo.
    """

    c = pd.read_csv(
        ARQ_COLETAS,
        usecols=["Sample", "Date", "Kg MS/ha"],
        parse_dates=["Date"]
    )

    datas = sorted(
        c[c["Sample"] == sample]["Date"]
    )

    if len(datas) < 2:
        print(
            f"{sample} tem só {len(datas)} coleta: "
            "não forma nenhum intervalo."
        )
        return

    ant = c[
        (c["Sample"] == sample) &
        (c["Date"] == datas[0])
    ].iloc[0]

    atual = c[
        (c["Sample"] == sample) &
        (c["Date"] == datas[1])
    ].iloc[0]

    numerodias = (
        atual["Date"] - ant["Date"]
    ).days

    taxa = calcular_taxa_acumulo(
        ant["Kg MS/ha"],
        atual["Kg MS/ha"],
        numerodias
    )

    clima = pd.read_csv(
        ARQ_CLIMA,
        parse_dates=["Date"]
    )

    j = clima[
        (clima["Sample"] == sample) &
        (clima["Date"] >= datas[0]) &
        (clima["Date"] <= datas[1])
    ]

    x = j["TEMP_MIN (ºC)"]

    print(
        f"\nPonto {sample} "
        f"(potreiro {potreiro_de(sample)})"
    )

    print("\n--- Informações das coletas ---")

    print(
        f"Coleta anterior: {ant['Date'].date()}"
    )

    print(
        f"Coleta atual: {atual['Date'].date()}"
    )

    print(
        f"Massa anterior: {ant['Kg MS/ha']} kg MS/ha"
    )

    print(
        f"Massa atual: {atual['Kg MS/ha']} kg MS/ha"
    )

    print(
        f"Intervalo: {numerodias} dias"
    )

    print("\n--- Cálculo da taxa de acúmulo ---")

    print(
        f"TA = ({atual['Kg MS/ha']} - "
        f"{ant['Kg MS/ha']}) / {numerodias}"
    )

    print(
        f"TA = {taxa:.4f} kg MS/ha/dia"
        if pd.notna(taxa)
        else "Não foi possível calcular a taxa."
    )

    print("\n--- Resumo climático ---")

    print(
        f"Dias com clima na janela: {len(x)}"
    )

    print(
        "Primeiras temperaturas mínimas:",
        [round(v, 1) for v in x.head(5)],
        "..."
    )

    if len(x) > 0:
        print(
            f"Média da temperatura mínima: {x.mean():.4f}"
        )

        print(
            f"Desvio padrão (n-1): {x.std():.4f}"
        )

        print(
            f"Variância: {x.var():.4f}"
        )


if __name__ == "__main__":

    if "--exemplo" in sys.argv:

        indice = sys.argv.index("--exemplo")

        if indice + 1 >= len(sys.argv):
            print("Informe o Sample. Exemplo: --exemplo AZI5")
            sys.exit(1)

        exemplo(sys.argv[indice + 1])

    else:

        df = montar()

        df.to_csv(
            ARQ_SAIDA,
            sep=";",
            index=False,
            decimal=","
        )

        print(
            f"\n{len(df)} intervalos gravados em {ARQ_SAIDA}"
        )

        print(
            "Intervalos fora da faixa de 25 a 64 dias do e1: "
            f"{int(df['fora_faixa_e1'].sum())}"
        )

        print(
            "Intervalos em que o número de dias com clima "
            "não é numerodias+1: "
            f"{int((df['dias_clima'] != df['numerodias'] + 1).sum())}"
        )

        print(
            "Taxas de acúmulo não calculadas: "
            f"{int(df['taxaacumulo'].isna().sum())}"
        )

        print(
            "Valores ausentes no dataset: "
            f"{int(df.isna().sum().sum())}"
        )

