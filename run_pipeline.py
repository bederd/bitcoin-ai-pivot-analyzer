from src.data_loader import fetch_crypto_data, fetch_fear_and_greed
from src.features import add_technical_indicators
from src.train import train_model

def main():
    # 1. Veri Çekme
    try:
        df = fetch_crypto_data(limit=2000, batches=2) # Test için az batch
        fg_df = fetch_fear_and_greed()
    except Exception as e:
        print(f"Veri çekme hatası: {e}")
        return

    # 2. Özellik Mühendisliği
    try:
        df = add_technical_indicators(df, fg_df)
        print(f"İşlenmiş veri boyutu: {df.shape}")
        # print(df.head())
    except Exception as e:
        print(f"Özellik çıkarma hatası: {e}")
        return

    # 3. Model Eğitimi
    try:
        train_model(df)
    except Exception as e:
        print(f"Model eğitim hatası: {e}")

if __name__ == "__main__":
    main()
