import requests
import pandas as pd
import time

CRYPTOCOMPARE_API_KEY = "8cf2bb2b4f34d479209772e3a0d35a4bbb02846da3d49a0e5ca1905fe58f411b"

def fetch_crypto_data(symbol="BTC", currency="USD", limit=2000, batches=5):
    """
    CryptoCompare API'den geçmiş saatlik verileri çeker.
    """
    url = "https://min-api.cryptocompare.com/data/v2/histohour"
    all_data = []
    to_ts = int(time.time())

    print(f"Veri çekiliyor: {symbol}/{currency}, Toplam {batches} paket...")

    for i in range(batches):
        params = {
            "fsym": symbol,
            "tsym": currency,
            "limit": limit,
            "toTs": to_ts,
            "api_key": CRYPTOCOMPARE_API_KEY
        }
        try:
            response = requests.get(url, params=params)
            data = response.json()

            if "Data" in data and "Data" in data["Data"]:
                batch_data = data["Data"]["Data"]
                all_data = batch_data + all_data
                to_ts = batch_data[0]["time"] - 1
            else:
                print(f"Uyarı: {i+1}. batch alınamadı veya veri sonlandı.")
                break
        except Exception as e:
            print(f"Hata oluştu: {e}")
            break

    if not all_data:
        raise ValueError("Hiç veri çekilemedi!")

    df = pd.DataFrame(all_data)
    df["timestamp"] = pd.to_datetime(df["time"], unit="s")
    df.set_index("timestamp", inplace=True)
    df = df[["open", "high", "low", "close", "volumefrom", "volumeto"]]
    df.rename(columns={"volumefrom": "volume_from", "volumeto": "volume_to"}, inplace=True)
    
    print(f"✅ Toplam saatlik veri adedi: {len(df)}")
    return df

def fetch_fear_and_greed():
    """
    Fear and Greed verisini çeker ve saatlik olarak ileri doldurur.
    """
    print("Fear & Greed verisi çekiliyor...")
    fg_url = "https://api.alternative.me/fng/?limit=0&format=json"
    
    try:
        fg_data = requests.get(fg_url).json()
        fg_df = pd.DataFrame(fg_data['data'])
        fg_df['timestamp'] = pd.to_datetime(fg_df['timestamp'], unit='s')
        fg_df['value'] = fg_df['value'].astype(float)
        fg_df.set_index('timestamp', inplace=True)
        # Saatlik veriye ileri doldurma ile uydur (resample 'h')
        fg_df = fg_df.resample('h').ffill()
        return fg_df
    except Exception as e:
        print(f"Fear & Greed verisi çekilirken hata: {e}")
        return pd.DataFrame()

def fetch_available_coins(limit=100):
    """
    CryptoCompare API'den en yüksek piyasa değerine sahip coinlerin listesini çeker.
    """
    url = "https://min-api.cryptocompare.com/data/top/mktcapfull"
    params = {
        "limit": limit,
        "tsym": "USD",
        "api_key": CRYPTOCOMPARE_API_KEY
    }
    
    try:
        response = requests.get(url, params=params)
        data = response.json()
        
        coins = []
        if "Data" in data:
            for item in data["Data"]:
                if "CoinInfo" in item:
                    symbol = item["CoinInfo"]["Name"]
                    fullname = item["CoinInfo"]["FullName"]
                    coins.append(f"{symbol}")
        
        return coins if coins else ["BTC", "ETH", "SOL", "AVAX", "XRP", "DOGE"]
    except Exception as e:
        print(f"Coin listesi çekilemedi: {e}")
        return ["BTC", "ETH", "SOL", "AVAX", "XRP", "DOGE"] # Fallback
