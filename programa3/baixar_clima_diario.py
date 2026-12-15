"""Baixa o clima DIÁRIO (Open-Meteo, ERA5) de cada ponto do Complete_data.csv.

Uso:
    python baixar_clima_diario.py --teste   # 1 ponto, 5 dias, só imprime
    python baixar_clima_diario.py           # baixa tudo e valida

Pode ser interrompido e rodado de novo: continua dos pontos que faltam.
Precisa de: pip install pandas requests
"""
import os
import sys
import time

import pandas as pd
import requests

ARQ_ENTRADA = "Complete_data.csv"
ARQ_SAIDA = "clima_diario.csv"
URL = "https://archive-api.open-meteo.com/v1/era5"

DIARIAS = ("temperature_2m_max,temperature_2m_min,shortwave_radiation_sum,"
           "rain_sum,windspeed_10m_max,et0_fao_evapotranspiration")

HORARIAS = "temperature_2m,windspeed_10m,relativehumidity_2m,pressure_msl"

RENOMEAR = {
    "time": "Date",
    "temperature_2m_max": "TEMP_MAX (ºC)",
    "temperature_2m_min": "TEMP_MIN (ºC)",
    "shortwave_radiation_sum": "RAD_SOL (MJ/m²)",
    "rain_sum": "RAIN (mm)",
    "windspeed_10m_max": "WIND_SPD (km/h)",
    "et0_fao_evapotranspiration": "EVAPOT (mm)",
}
COMPARAR = ["TEMP_MAX (ºC)", "TEMP_MIN (ºC)", "RAD_SOL (MJ/m²)", "RAIN (mm)",
            "WIND_SPD (km/h)", "EVAPOT (mm)", "PRES_ATM (hPa)", "HUM_REL (%)"]
COLUNAS = ["Sample", "Lat", "Long", "Date"] + COMPARAR + ["TEMP_MED (ºC)", "WIND_MEAN (km/h)"]


def baixar(lat, lon, inicio, fim):
    params = dict(latitude=lat, longitude=lon, start_date=inicio, end_date=fim,
                  daily=DIARIAS, hourly=HORARIAS, timezone="auto")
    for tentativa in range(5):
        try:
            r = requests.get(URL, params=params, timeout=180)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            espera = 10 * (tentativa + 1)
            print(f"  falha de conexão/tempo esgotado ({type(e).__name__}); "
                  f"tentativa {tentativa + 1}/5, aguardando {espera} s...")
            time.sleep(espera)
            continue
        if r.status_code == 200:
            return r.json()
        try:
            motivo = r.json().get("reason", r.text)
        except ValueError:
            motivo = r.text
        if r.status_code == 429:
            print(f"  API recusou por limite de uso (429): {motivo}")
            if "minutely" in str(motivo).lower() and tentativa < 4:
                print("  limite por minuto: aguardando 70 s e tentando de novo...")
                time.sleep(70)
                continue
            raise RuntimeError("Limite de uso da API atingido. Rode de novo mais tarde "
                               "(o script continua de onde parou). Motivo: " + str(motivo))
        if r.status_code == 400:
            raise RuntimeError(f"A API recusou o pedido (400): {motivo}")
        print(f"  erro {r.status_code}: {motivo} (tentativa {tentativa + 1}/5)")
        time.sleep(2 ** tentativa)
    raise RuntimeError("Falha após 5 tentativas. Rode de novo mais tarde; o script continua de onde parou.")

def para_tabela(js, sample, lat, lon):
    dia = pd.DataFrame(js["daily"]).rename(columns=RENOMEAR)
    hora = pd.DataFrame(js["hourly"])
    hora["Date"] = hora["time"].str[:10]  # dia local, como no MontadoDB (timezone=auto)
    medias = hora.groupby("Date").agg(**{
        "PRES_ATM (hPa)": ("pressure_msl", "mean"),
        "HUM_REL (%)": ("relativehumidity_2m", "mean"),
        "TEMP_MED (ºC)": ("temperature_2m", "mean"),
        "WIND_MEAN (km/h)": ("windspeed_10m", "mean"),
    }).reset_index()
    tab = dia.merge(medias, on="Date")
    tab.insert(0, "Sample", sample)
    tab.insert(1, "Lat", lat)
    tab.insert(2, "Long", lon)
    return tab[COLUNAS]


def validar(c):
    s = pd.read_csv(ARQ_SAIDA)
    s["Date"] = pd.to_datetime(s["Date"])
    m = c.merge(s, on=["Sample", "Date"], suffixes=("", "_novo"))
    print(f"\nValidação: {len(m)} de {len(c)} linhas do Complete_data encontradas.")
    for col in COMPARAR:
        dif = (m[col] - m[col + "_novo"]).abs()
        print(f"  {col}: diferença máxima = {dif.max():.3f} | média = {dif.mean():.3f}")


def main():
    teste = "--teste" in sys.argv
    c = pd.read_csv(ARQ_ENTRADA)
    c["Date"] = pd.to_datetime(c["Date"])
    pontos = c.groupby("Sample").agg(Lat=("Lat", "first"), Long=("Long", "first"),
                                     ini=("Date", "min"), fim=("Date", "max")).reset_index()
    if teste:
        pontos = pontos.head(1).copy()
        pontos["fim"] = pontos["ini"] + pd.Timedelta(days=4)
        feitos = set()
    else:
        feitos = set(pd.read_csv(ARQ_SAIDA)["Sample"]) if os.path.exists(ARQ_SAIDA) else set()

    for _, p in pontos.iterrows():
        if p.Sample in feitos:
            continue
        js = baixar(p.Lat, p.Long, p.ini.date(), p.fim.date())
        tab = para_tabela(js, p.Sample, p.Lat, p.Long)
        if teste:
            print(tab.to_string())
            return
        tab.to_csv(ARQ_SAIDA, mode="a", header=not os.path.exists(ARQ_SAIDA), index=False)
        print(f"{p.Sample}: {len(tab)} dias gravados ({p.ini.date()} a {p.fim.date()})")
        time.sleep(1)
    validar(c)


if __name__ == "__main__":
    main()