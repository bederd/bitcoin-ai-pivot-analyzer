import pandas as pd
import numpy as np

def calculate_market_regime(df):
    """
    Detects market regime (Bull, Bear, Chop) based on simple technicals.
    Source: VibeshipSpawner/quantitative-research -> Simple Regime Indicators
    """
    # Calculate indicators
    sma_50 = df['close'].rolling(50).mean()
    sma_200 = df['close'].rolling(200).mean()
    
    # Volatility (Annualized)
    # Crypto markets operate 24/7, so 365 days usually, but standard finance uses 252.
    # We'll use 365 for crypto context or stick to simple std dev of returns.
    volatility = df['close'].pct_change().rolling(20).std() * np.sqrt(365)
    
    # Average volatility (long term)
    avg_vol = volatility.rolling(200).mean()
    
    regime = pd.Series(index=df.index, dtype=object)
    regime[:] = "Chop" # Default
    
    # Bull: Price > 50 > 200 and Volatility is manageable (not extreme crash mode)
    # Note: High volatility often accompanies crashes (Bear).
    bull_mask = (df['close'] > sma_50) & (sma_50 > sma_200)
    regime[bull_mask] = "Bull"
    
    # Bear: Price < 50 < 200
    bear_mask = (df['close'] < sma_50) & (sma_50 < sma_200)
    regime[bear_mask] = "Bear"
    
    return regime

def select_training_data(df, lookback_window=None):
    """
    Selects the most relevant training data based on the CURRENT market regime.
    """
    print("\n🕵️ AJAN: Veri Seçimi Optimize Ediliyor (Regime Detection)...")
    
    # 1. Detect Regimes for all history
    df_regime = df.copy()
    df_regime['regime'] = calculate_market_regime(df_regime)
    
    # 2. Identify Current Regime (Last few candles)
    # Use mode of last 24 hours (approx 24 candles if hourly) to be stable
    current_regime = df_regime['regime'].iloc[-24:].mode()[0]
    print(f"   ➤ Şu Anki Piyasa Rejimi: {current_regime.upper()}")
    
    # 3. Filter History
    # We want to train mostly on data that matches the current regime.
    # However, exclusively training on one regime might make the model forget others (catastrophic forgetting).
    # Strategy: Weight the data or simply oversample the current regime.
    # Simple approach for now: Filter to keep ALL 'Current Regime' data + 20% of others for robustness.
    
    relevant_data = df_regime[df_regime['regime'] == current_regime]
    other_data = df_regime[df_regime['regime'] != current_regime].sample(frac=0.3, random_state=42) # Keep 30% of others
    
    # Combine and sort by date
    training_set = pd.concat([relevant_data, other_data]).sort_index()
    
    print(f"   ➤ Seçilen Veri: {len(relevant_data)} mum (Rejim Uygun) + {len(other_data)} mum (Çeşitlilik)")
    print(f"   ➤ Toplam Eğitim Seti: {len(training_set)} / {len(df)} mum")
    
    return training_set

# Integration into train.py
# In train_model function, before splitting:
# df_train = select_training_data(df)
