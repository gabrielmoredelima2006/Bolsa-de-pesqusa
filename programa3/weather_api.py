import requests
import json
import datetime
import time

hoje = datetime.date.today()
amh = hoje + datetime.timedelta(days=1) # previsão máxima de 7 dias
prox_semana = hoje + datetime.timedelta(days=7) # previsão máxima de 7 dias
semana_ant = hoje - datetime.timedelta(days=7) # previsão máxima de 7 dias
ontem = hoje - datetime.timedelta(days=1)
sem_dados = hoje - datetime.timedelta(days=6)
ano_ant = hoje - datetime.timedelta(days=365)
hoje = str(hoje)
amh = str(amh)

# Create your key in: https://openweathermap.org/appid
key = '8eea359da41ed2de4d249aafe0494ea8'

def coleta_dados_comp(r):
    j = 0
    press_atm = 0
    hum = 0
    chuva = 0
    neve = 0
    angs = []
    for data in r['list']:
        j += 1
        if j == 1:
            temp_max = float(data['main']['temp'])
            temp_min = float(data['main']['temp'])
            wind_max = float(data['wind']['speed'])
        else:
            if float(data['main']['temp']) > temp_max:
                temp_max = float(data['main']['temp'])
            if float(data['main']['temp']) < temp_min:
                temp_min = float(data['main']['temp'])
            if float(data['wind']['speed']) > wind_max:
                wind_max = float(data['wind']['speed'])
        press_atm += int(data['main']['pressure'])
        try:
            chuva += float(data['rain']['1h'])
        except KeyError:
            chuva += 0
        try:
            neve += float(data['snow']['1h'])
        except KeyError:
            neve += 0
        hum += float(data['main']['humidity'])
        angs.append(float(data['wind']['speed']))
    angs.sort()
    if len(angs) % 2 == 0:  # mediana para direção do vento
        mediana1 = angs[len(angs) // 2]
        mediana2 = angs[len(angs) // 2 - 1]
        dir_vento = (mediana1 + mediana2) / 2
    else:
        dir_vento = angs[len(angs) // 2]
    return str(temp_max), str(temp_min), str(press_atm / j), str(chuva), str(neve), str(hum / j), str(
        wind_max), dir_vento


def coleta_dados_comp2(r, data_c):
    hum = 0
    pres = 0
    for i in range(0, 24):
        hum += r['hourly']['relativehumidity_2m'][i]
        pres += r['hourly']['pressure_msl'][i]
    return hum / 24, pres / 24


def complemento(data_c, latitude, longitude):
    cnt = 24  # próximo dia
    response = requests.get(
        f"https://history.openweathermap.org/data/2.5/history/city?lat={latitude}&lon={longitude}&type=hour&start={data_c}&cnt={cnt}&appid={key}&units=metric&lang=pt_br")
    if response.status_code == 200:  # requisição bem sucedida
        return coleta_dados_comp(response.json())
    else:
        print(f"ERRO (open weather map)" + str(response.status_code) + ": " + response.json()['message'])


def complemento2(data_c, latitude, longitude):
    response = requests.get(
        f"https://archive-api.open-meteo.com/v1/era5?latitude={latitude}&longitude={longitude}&start_date={data_c}&end_date={hoje}&hourly=relativehumidity_2m,pressure_msl&timezone=auto")
    if response.status_code == 200:  # requisição bem sucedida
        return coleta_dados_comp2(response.json(), data_c)
    else:
        print(f"ERRO (open meteo)" + str(response.status_code) + ": " + response.json()['message'])


def get_data(r, lat, lon):
    for i in range(0, len(r['daily']['time'])):
        time_t = r['daily']['time'][i].split('-')
        data_ini = datetime.datetime(int(time_t[0]), int(time_t[1]), int(time_t[2]))
        start = int(time.mktime(data_ini.utctimetuple()))
        temp = complemento(start, lat, lon)
        wdata = []
        
        if (r['daily']['temperature_2m_max'][i] is None):
            wdata.append(temp[0])
        else:
            wdata.append(r['daily']['temperature_2m_max'][i])

        if (r['daily']['temperature_2m_min'][i] is None):
            wdata.append(temp[1])
        else:
            wdata.append(r['daily']['temperature_2m_min'][i])

        if (r['daily']['shortwave_radiation_sum'][i] is None):
            wdata.append(r['daily']['shortwave_radiation_sum'][i])
        else:
            wdata.append(r['daily']['shortwave_radiation_sum'][i])

        if (r['daily']['rain_sum'][i] is None):
            wdata.append(temp[3])
        else:
            wdata.append(r['daily']['rain_sum'][i])

        if (r['daily']['windspeed_10m_max'][i] is None):
            wdata.append(temp[6])
        else:
            wdata.append(r['daily']['windspeed_10m_max'][i])

        if (r['daily']['et0_fao_evapotranspiration'][i] is None):
            wdata.append(r['daily']['et0_fao_evapotranspiration'][i])
        else:
            wdata.append(r['daily']['et0_fao_evapotranspiration'][i])

        temp2 = complemento2(r['daily']['time'][i], lat, lon)
        try:
            wdata.append(temp[2])
        except TypeError:
            wdata.append(temp2[1])

        try:
            wdata.append(temp[5])
        except:
            wdata.append(temp2[0])

        return wdata


def open_meteo_historical(lat, lon, i, f):
    response = requests.get(
        f"https://archive-api.open-meteo.com/v1/era5?latitude={lat}&longitude={lon}&start_date={i}&end_date={f}&daily=temperature_2m_max,temperature_2m_min,sunrise,sunset,shortwave_radiation_sum,precipitation_sum,rain_sum,snowfall_sum,precipitation_hours,windspeed_10m_max,windgusts_10m_max,winddirection_10m_dominant,et0_fao_evapotranspiration&timezone=auto")
    if response.status_code == 200:  # requisição bem sucedida
        wdata = get_data(response.json(), lat, lon)
    else:
        print(f"ERRO (open meteo) " + str(response.status_code) + ": " + response.json()['reason'])
        if response.json()['reason'].startswith("Parameter 'end_date' is out of allowed range from"):
            print("mudando data para ultima disponível")
            n_fim = response.json()['reason'].split()[len(response.json()['reason'].split()) - 1]
            wdata = open_meteo_historical(lat, lon, i, n_fim)
    return wdata


def open_meteo_previsao(lat, lon, i, f):
    response = requests.get(
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&daily=weathercode,temperature_2m_max,temperature_2m_min,sunrise,sunset,precipitation_sum,rain_sum,showers_sum,snowfall_sum,precipitation_hours,windspeed_10m_max,windgusts_10m_max,winddirection_10m_dominant,shortwave_radiation_sum,et0_fao_evapotranspiration&timezone=auto&start_date={i}&end_date={f}")
    if response.status_code == 200:  # requisição bem sucedida
        get_data(response.json(), lat, lon)
    else:
        print(f"ERRO (open meteo)" + str(response.status_code) + ": " + response.json()['reason'])