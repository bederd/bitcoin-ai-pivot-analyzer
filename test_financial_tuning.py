from src.data_loader import fetch_crypto_data, fetch_fear_and_greed
from src.features import add_technical_indicators
from src.train import train_model

def main():
    print("Test script started...")
    # 1. Veri Çekme
    try:
        # Load enough data for meaningful Regime identification
        df = fetch_crypto_data(limit=2000, batches=2) 
        fg_df = fetch_fear_and_greed()
    except Exception as e:
        print(f"Veri çekme hatası: {e}")
        return

    # 2. Özellik Mühendisliği
    try:
        df = add_technical_indicators(df, fg_df)
        print(f"İşlenmiş veri boyutu: {df.shape}")
    except Exception as e:
        print(f"Özellik çıkarma hatası: {e}")
        return

    # 3. Model Eğitimi (Advanced Mode)
    try:
        print("\n--- TEST: ADVANCED MODE WITH DATA SELECTION ---")
        model = train_model(df, mode="advanced")
        
        # 4. TEST SMART LEVELS (Inference)
        print("\n--- TEST: SMART LEVELS CALCULATION ---")
        from src.analysis import calculate_smart_levels
        current_price = df["close"].iloc[-1]
        levels = calculate_smart_levels(model, df, current_price)
        print(f"✅ Smart Levels calculatated: {len(levels)} levels found.")
        
    except Exception as e:
        print(f"Model eğitim/test hatası: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
