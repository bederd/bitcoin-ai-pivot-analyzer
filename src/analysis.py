import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import ta
from src.features import untested_break_strength

def calculate_smart_levels(model, df, current_price, range_percent=0.05, step=50):
    """
    Mevcut fiyat etrafında tarama yaparak 'Smart Levels' (Dönüş potansiyeli yüksek seviyeler) bulur.
    range_percent: Fiyatın ne kadar altı ve üstü taranacak (örnek 0.05 = %5)
    step: Fiyat adımları (örnek 50 USD)
    """
    print("Smart Levels hesaplanıyor...")
    
    # Tarama aralığı
    delta = current_price * range_percent
    min_level = max(0, current_price - delta)
    max_level = current_price + delta
    
    price_candidates = np.arange(min_level, max_level, step)
    
    current_row = df.iloc[-1]
    
    smart_levels = []
    
    # Modelin beklediği özellik sırası
    # Try to get from model, otherwise fallback to default list but filtered
    if hasattr(model, "feature_names_in_"):
        features = list(model.feature_names_in_)
    else:
         features = [
            "close", "volume_from", "volume_to", "touch_count",
            "rsi", "atr",
            "macd", "macd_signal", "fear_greed",
            "fib_distance", "near_fib",
            "dist_to_vwap", "relative_volume"
        ]
    
    # Pre-calculate rolling sums for VWAP simulation (last 23 hours to add 1 simulated hour)
    # rolling_tp_vol and rolling_vol should be in df from features.py, if not we recalculate partial
    if "rolling_tp_vol" not in df.columns:
        # Fallback if features weren't saved with these columns (e.g. old model training)
        # But for new logic we assume they exist.
        pass

    last_rsi_subset = df["close"].iloc[-14:].values # For RSI window
    
    for level in price_candidates:
        # Simülasyon satırı oluştur
        sim = current_row.copy()
        sim["close"] = level
        
        # --- İYİLEŞTİRİLMİŞ RSI SİMÜLASYONU ---
        # Basit oran yerine gerçek formüle yakın hesaplama
        # Geçmiş 14 kapanış + yeni 'level' ile RSI hesapla
        extended_series = pd.Series(np.append(last_rsi_subset, level))
        sim_rsi = ta.momentum.rsi(extended_series, window=14).iloc[-1]
        sim["rsi"] = sim_rsi
        
        sim["atr"] = 0.015 * level 
        sim["volume_from"] = current_row["volume_from"] 
        sim["volume_to"] = current_row["volume_to"] 
        sim["touch_count"] = int(np.clip(np.abs(current_row["close"] - level) // 50, 0, 6))
        
        # untested_break_strength (Mevcut logic)
        ubs = untested_break_strength(level, df)
        
        # Diğerleri sabit
        sim["macd"] = current_row["macd"]
        sim["macd_signal"] = current_row["macd_signal"]
        sim["fear_greed"] = current_row["fear_greed"]

        # --- VWAP SİMÜLASYONU ---
        current_vwap = current_row.get("vwap", level) 
        sim["dist_to_vwap"] = (level - current_vwap) / current_vwap
        
        # --- RVOL SIMULATION ---
        # Assume volume is same as last (neutral assumption)
        # Recalculate RVOL if vol_ma_20 exists
        if "vol_ma_20" in current_row:
             sim["relative_volume"] = sim["volume_from"] / current_row["vol_ma_20"]
        else:
             sim["relative_volume"] = 1.0 # Default fallback
        
        # Fibonacci Simulation
        r_high = current_row.get("rolling_high", current_row["high"])
        r_low = current_row.get("rolling_low", current_row["low"])
        
        # Adjust if simulated price breaks range
        if level > r_high: r_high = level
        if level < r_low: r_low = level
        
        fib_levels = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1]
        
        if r_high == r_low:
             sim["fib_distance"] = 0
             sim["near_fib"] = 0
        else:
            diff = r_high - r_low
            f_levels = [r_low + diff * l for l in fib_levels]
            min_dist = min([abs(level - l) for l in f_levels])
            sim["fib_distance"] = min_dist / diff
            sim["near_fib"] = 1 if sim["fib_distance"] < 0.02 else 0
        
        # Tahmin için DataFrame
        # IMPORTANT: Select only features expected by model to avoid errors
        row_df = pd.DataFrame([sim], columns=df.columns) # Create DF with all columns first
        row_df = row_df[features] # Then filter to model features
        
        # Tahmin
        prob = model.predict_proba(row_df)[0][1]
        
        # Olasılık düzeltme
        adjusted_prob = prob * (0.5 if ubs == 1 else 1.0) # Notebook 458: adjusted_prob = prob * (0.5 if sim["untested_break_strength"] == 1 else 1.0)
        # Wait, notebook says: return 0 if retested else 1. So 1 means untested (fresh break).
        # Notebook 458: if untested (1), prob is halved? "prob * (0.5 if ... == 1 else 1.0)"
        # This implies untested levels have LOWER probability of reversal (maybe because momentum is strong?). 
        # Or maybe the notebook logic intended "if retested (0) then halve"?
        # Let's stick to exact notebook code: 
        # "prob * (0.5 if sim["untested_break_strength"] == 1 else 1.0)"
        
        smart_levels.append((level, adjusted_prob))

    return smart_levels

def filter_smart_levels(smart_levels, threshold_group=150):
    """
    Olasılıkları ölçekler, zirveleri bulur ve gruplar.
    """
    if not smart_levels:
        return []

    levels = np.array([x[0] for x in smart_levels])
    probs = np.array([x[1] for x in smart_levels])

    # Normalize probs
    if np.max(probs) != np.min(probs):
        probs_scaled = (probs - np.min(probs)) / (np.max(probs) - np.min(probs))
    else:
        probs_scaled = probs
        
    # Find peaks
    peaks, _ = find_peaks(probs_scaled, distance=1)
    
    # Select peak levels
    peak_levels = []
    for i in peaks:
        peak_levels.append((levels[i], probs_scaled[i]))
        
    # Grouping
    peak_levels.sort(key=lambda x: x[0])
    
    grouped = []
    if not peak_levels:
        return []
        
    current_group = [peak_levels[0]]
    
    for i in range(1, len(peak_levels)):
        lvl, prob = peak_levels[i]
        last_lvl = current_group[-1][0]
        
        if abs(lvl - last_lvl) <= threshold_group:
            current_group.append((lvl, prob))
        else:
            grouped.append(current_group)
            current_group = [(lvl, prob)]
    grouped.append(current_group)
    
    # Her gruptan en yüksek olasılıklı olanı seç
    final_levels = []
    for group in grouped:
        best = max(group, key=lambda x: x[1])
        final_levels.append(best)
        
    return final_levels
