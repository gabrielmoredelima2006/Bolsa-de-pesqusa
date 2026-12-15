
import pandas as pd

# Arquivos
arquivo_entrada = "dataset_intervalo.csv"
arquivo_saida = "dados_media_potreiro.csv"

# Colunas que não devem ser convertidas para números
colunas_identificadoras = {
    "Sample",
    "Potreiro",
    "data",
    "data_anterior",
    "fora_faixa_e1"
}

# Carregar os dados como texto inicialmente
df = pd.read_csv(
    arquivo_entrada,
    sep=";",
    dtype=str,
    encoding="utf-8-sig"
)

# Remover espaços dos nomes das colunas
df.columns = df.columns.str.strip()

# Corrigir o nome da última coluna do dataset antigo,
# caso ela esteja identificada como "--"
if "--" in df.columns and "Kg MS/ha" not in df.columns:
    df.rename(columns={"--": "Kg MS/ha"}, inplace=True)

# Garantir que a data esteja no formato correto
df["data"] = pd.to_datetime(df["data"], errors="coerce")

# Converter as demais colunas para valores numéricos
# Aceita tanto ponto quanto vírgula como separador decimal
for coluna in df.columns:

    if coluna not in colunas_identificadoras:

        valores = (
            df[coluna]
            .astype(str)
            .str.strip()
            .str.replace(",", ".", regex=False)
        )

        df[coluna] = pd.to_numeric(valores, errors="coerce")

# Identificar as colunas numéricas
colunas_numericas = [
    coluna
    for coluna in df.columns
    if coluna not in colunas_identificadoras
    and pd.api.types.is_numeric_dtype(df[coluna])
]

# Agrupar por potreiro e data e calcular as médias
df_media = (
    df.groupby(["Potreiro", "data"], as_index=False)[colunas_numericas]
      .mean()
)

# Arredondar as médias para duas casas decimais
df_media[colunas_numericas] = df_media[colunas_numericas].round(2)

# Salvar resultado
df_media.to_csv(
    arquivo_saida,
    sep=";",
    index=False,
    decimal=","
)

print("\nMédias calculadas com sucesso!")
print(f"Total de registros originais: {len(df)}")
print(f"Total de registros após agrupamento: {len(df_media)}")
print(f"Arquivo salvo em: {arquivo_saida}")

print("\nColunas numéricas utilizadas no cálculo:")
print(colunas_numericas)

# Informar se a taxa de acúmulo foi calculada
if "taxaacumulo" in df_media.columns:
    print("\nMédia da taxa de acúmulo calculada com sucesso!")
    print(df_media[["Potreiro", "data", "taxaacumulo"]].head(10))
else:
    print("\nDataset antigo detectado: não possui a coluna taxaacumulo.")

print("\nPrimeiros 10 registros:")
print(df_media.head(10))
