import pandas as pd
import numpy as np
import ta
from sklearn.preprocessing import LabelEncoder

def add_technical_indicators(df, fg_df):
    """
    DataFrame'e teknik indikatörleri ve pivot özelliklerini ekler.
    """
    print("Teknik indikatörler hesaplanıyor...")
    
    # Pivot seviyeleri
    df["pivot"] = (df["high"] + df["low"] + df["close"]) / 3
    df["support1"] = 2 * df["pivot"] - df["high"]
    df["resistance1"] = 2 * df["pivot"] - df["low"]
    
    # Fear & Greed birleştirme
    if not fg_df.empty:
        df = df.merge(fg_df[["value"]], left_index=True, right_index=True, how="left")
        df.rename(columns={"value": "fear_greed"}, inplace=True)
        df["fear_greed"] = df["fear_greed"].ffill()
    else:
        df["fear_greed"] = 50 # Varsayılan nötr değer
    
    # Pivot teması
    def touched_pivot(row, threshold=0.002):
        return abs(row["close"] - row["pivot"]) / row["pivot"] < threshold

    df["touched"] = df.apply(touched_pivot, axis=1)
    df["touch_count"] = df["touched"].rolling(window=12, min_periods=1).sum().astype(int)

    def categorize_touch_count(x):
        if x <= 1:
            return "low"
        elif 2 <= x <= 3:
            return "medium"
        else:
            return "high"

    # Teknik İndikatörler
    macd = ta.trend.MACD(close=df["close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    
    df["touch_category"] = df["touch_count"].apply(categorize_touch_count)
    df["rsi"] = ta.momentum.RSIIndicator(close=df["close"], window=14).rsi()
    df["atr"] = ta.volatility.AverageTrueRange(high=df["high"], low=df["low"], close=df["close"], window=14).average_true_range()
    
    # VWAP Calculation (Rolling 24h for Crypto)
    # VWAP = Sum(Price * Volume) / Sum(Volume)
    v = df['volume_from']
    p = df['close'] # Or (High+Low+Close)/3 typical price
    tp = (df['high'] + df['low'] + df['close']) / 3
    
    # 24-hour rolling VWAP
    df['rolling_tp_vol'] = (tp * v).rolling(window=24).sum()
    df['rolling_vol'] = v.rolling(window=24).sum()
    df['vwap'] = df['rolling_tp_vol'] / df['rolling_vol']
    
    # Distance to VWAP (Normalized)
    # Positive = Above VWAP (Bullish/Overextended), Negative = Below VWAP
    df['dist_to_vwap'] = (df['close'] - df['vwap']) / df['vwap']
    
    # RELATIVE VOLUME (RVOL) - Financial Logic: High RVOL suggests reversal/breakout
    # Volume / 20-period Moving Average of Volume
    df['vol_ma_20'] = df['volume_from'].rolling(window=20).mean()
    df['relative_volume'] = df['volume_from'] / df['vol_ma_20']
    
    # Fibonacci Features
    # Son 100 periyotluk en yüksek ve en düşük değerler
    lookback_period = 100
    df["rolling_high"] = df["high"].rolling(window=lookback_period).max()
    df["rolling_low"] = df["low"].rolling(window=lookback_period).min()
    
    # Fibonacci Seviyeleri: 0, 0.236, 0.382, 0.5, 0.618, 0.786, 1
    fib_levels = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1]
    
    # Her satır için en yakın fibonacci seviyesine olan uzaklığı hesapla
    def get_nearest_fib_distance(row):
        if pd.isna(row["rolling_high"]) or pd.isna(row["rolling_low"]) or row["rolling_high"] == row["rolling_low"]:
            return 0
            
        diff = row["rolling_high"] - row["rolling_low"]
        levels = [row["rolling_low"] + diff * level for level in fib_levels]
        
        # En yakın seviye bul
        distances = [abs(row["close"] - lvl) for lvl in levels]
        min_dist = min(distances)
        
        # Normalize edilmiş uzaklık (fiyat aralığına göre)
        return min_dist / diff

    df["fib_distance"] = df.apply(get_nearest_fib_distance, axis=1)
    
    # Yakınlık durumu (Bir fib seviyesine çok yakın mı?)
    df["near_fib"] = (df["fib_distance"] < 0.02).astype(int) # %2 yakınlık

    
    # Hedef Değişken (Target) Oluşturma
    df["next_close"] = df["close"].shift(-1)
    df["pivot_reversal"] = np.where(
        (df["touched"]) & (abs(df["next_close"] - df["pivot"]) > abs(df["close"] - df["pivot"])),
        1, 0
    )

    # Temizlik ve Encoding
    df.dropna(inplace=True)
    if "touch_category" in df.columns:
        le = LabelEncoder()
        df["touch_category_encoded"] = le.fit_transform(df["touch_category"])
        
    return df

def untested_break_strength(level, df, lookback=48, retest_tolerance=0.003):
    """
    Belirli bir seviyenin kırılma gücünü test eder.
    Büyük veri setlerinde yavaş olabilir, dikkatli kullanılmalı.
    """
    # Veri seti sonundan geriye doğru bak
    # Not: Bu fonksiyon dataframe üzerinde iterasyon yaptığı için yavaş olabilir.
    # Optimizasyon için sadece gerekli yerlerde çağrılmalı.
    
    # Pratiklik adına, bu fonksiyonu model eğitimi sırasında değil,
    # sadece "Smart Levels" tespiti sırasında (Prediction aşamasında) kullanacağız.
    # O yüzden buraya ekledim ama eğitimde tüm satırlar için çalıştırmayacağız.
    
    # df son n satırı al
    subset = df.iloc[-lookback-10:] 
    
    for i in range(-lookback, -1):
        if i - 1 < -len(subset):
            continue
        try:
            prev = subset["close"].iloc[i - 1]
            curr = subset["close"].iloc[i]
            
            if (prev < level < curr) or (prev > level > curr):
                after_cross = subset["close"].iloc[i:]
                if len(after_cross) < 7:
                    return 0 # Yeterli veri yok
                
                # Check for retest
                retested = any(abs(after_cross.iloc[j] - level) / level < retest_tolerance for j in range(1, min(7, len(after_cross))))
                return 0 if retested else 1
        except IndexError:
            continue
            
    return 0
