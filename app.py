import streamlit as st
# Trigger reload
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib

from src.data_loader import fetch_crypto_data, fetch_fear_and_greed, fetch_available_coins
from src.features import add_technical_indicators
from src.train import train_model, load_model, FEATURES
from src.analysis import calculate_smart_levels, filter_smart_levels

st.set_page_config(page_title="Bitcoin AI Pivot Analyzer", layout="wide", page_icon="📈")

st.title("₿ Bitcoin AI Destek/Direnç Analizi")
st.markdown("Makine öğrenmesi ile pivot dönüş noktalarını tahmin eden analiz aracı.")

# Sidebar - Ayarlar
# Sidebar - Ayarlar
with st.sidebar:
    st.header("⚙️ Ayarlar")
    
    # Coin Seçimi
    # Cache available coins to avoid re-fetching on every rerun
    if "available_coins" not in st.session_state:
        with st.spinner("Coin listesi güncelleniyor..."):
            st.session_state["available_coins"] = fetch_available_coins(limit=100)
    
    available_coins = st.session_state["available_coins"]
    
    # Default index for BTC
    btc_index = available_coins.index("BTC") if "BTC" in available_coins else 0
    
    symbol_input = st.selectbox("Coin Seçin", available_coins, index=btc_index)
    
    # Model Durumu
    # Load model specific to symbol
    model = load_model(symbol=symbol_input)
    
    if model:
        st.success(f"✅ Model Hazır ({symbol_input})")
    else:
        st.warning(f"⚠️ Model Bulunamadı ({symbol_input})")
    
    st.divider()
    
    # Eğitim Modu Seçimi
    train_mode_ui = st.radio(
        "🧠 Eğitim Stratejisi", 
        ["⚡ Hızlı (Tek Model)", "🧬 Gelişmiş (AutoML & Tuning & Finansal Bilim)"],
        index=1,
        help="Gelişmiş mod, Quantitative Research (IC Analizi) ile mantıklı özellikleri seçer ve model yarışması yapar."
    )
    mode_key = "fast" if "Hızlı" in train_mode_ui else "advanced"
    
    # Eğitim Butonu
    if st.button("🔄 Verileri Çek ve Modeli Eğit"):
        with st.status(f"İşlemler yapılıyor... ({symbol_input})", expanded=True) as status:
            st.write(f"{symbol_input} verileri çekiliyor...")
            try:
                # Pass symbol to fetch
                df = fetch_crypto_data(symbol=symbol_input, limit=2000, batches=5)
                fg_df = fetch_fear_and_greed()
                st.write("Veriler işleniyor...")
                df = add_technical_indicators(df, fg_df)
                
                if mode_key == "advanced":
                    st.write("🧬 Gelişmiş Eğitim Başlatıldı (Bu işlem biraz sürebilir)...")
                    st.write("- Farklı modeller (RF, GBM, AdaBoost) yarışıyor...")
                    st.write("- Hiperparametreler optimize ediliyor...")
                else:
                    st.write("Model eğitiliyor...")
                
                # Pass symbol to train
                model = train_model(df, mode=mode_key, symbol=symbol_input)
                st.write("Tamamlandı!")
                status.update(label="Eğitim Başarılı!", state="complete", expanded=False)
                
                # Model Bilgilerini Göster
                model_name = type(model).__name__
                st.success(f"🎯 Seçilen En İyi Model: **{model_name}**")
                
                with st.expander("Model Parametreleri (Uzman Ayarları)"):
                    st.json(model.get_params())
                
                st.rerun()
            except Exception as e:
                st.error(f"Hata: {e}")
                status.update(label="Hata Oluştu", state="error")

    # Özellik Önem Sıralaması (Model varsa göster)
    if model:
        st.divider()
        st.header("🧠 Model Analizi")
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            
            # Feature Source Selection
            # If model has saved feature names, use them. 
            # Otherwise use global FEATURES but ensure length matches.
            if hasattr(model, "feature_names_in_"):
                feature_names = model.feature_names_in_
            else:
                feature_names = FEATURES[:len(importances)] # Fallback: Truncate if mismatch
            
            feature_df = pd.DataFrame({
                "Özellik": feature_names,
                "Önem": importances
            }).sort_values(by="Önem", ascending=False)
            
            st.write("**Özellik Önem Sıralaması**")
            st.bar_chart(feature_df.set_index("Özellik"))
        else:
            st.info("Bu model türü özellik önemini desteklemiyor.")


# Ana Ekran
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("📊 Fiyat Grafiği ve Smart Levels")
    
    if model:
        # Son veriyi çek (analiz için hızlıca)
        # Not: Gerçek zamanlı analiz için tekrar veri çekmek lazım veya cache kullanmak lazım.
        # Basitlik için burada eğitim verisini kullanmıyoruz, taze veri çekelim ama az miktarda.
        
        # Cachelenmiş veri varsa kullan, yoksa çek
        if 'analysis_data' not in st.session_state:
            with st.spinner(f"{symbol_input} analizi için son veriler alınıyor..."):
                try:
                    # Sadece son 1000 saati çekelim hızlı olsun
                    df_current = fetch_crypto_data(symbol=symbol_input, limit=1000, batches=1)
                    fg_current = fetch_fear_and_greed()
                    df_current = add_technical_indicators(df_current, fg_current)
                    st.session_state['analysis_data'] = df_current
                except Exception as e:
                    st.error(f"Veri hatası: {e}")
                    df_current = None
        else:
            df_current = st.session_state['analysis_data']

        if df_current is not None:
            # Analiz Parametreleri
            current_price = df_current["close"].iloc[-1]
            
            # Sliderlar
            range_pct = st.slider("Tarama Aralığı (%)", 1, 20, 5) / 100.0
            
            # Analizi Çalıştır
            if st.button("🚀 Analizi Başlat"):
                with st.spinner("Yapay Zeka seviyeleri hesaplıyor..."):
                    raw_levels = calculate_smart_levels(model, df_current, current_price, range_percent=range_pct)
                    final_levels = filter_smart_levels(raw_levels)
                    
                    st.session_state['smart_levels'] = final_levels
            
            # Grafik Çizimi
            if 'smart_levels' in st.session_state:
                final_levels = st.session_state['smart_levels']
                
                # Matplotlib Grafiği
                fig, ax = plt.subplots(figsize=(12, 6))
                
                # Son 150 mum
                subset = df_current.iloc[-150:]
                ax.plot(subset.index, subset["close"], label="Fiyat", color="white", linewidth=1)
                
                # Arka plan ve stil
                fig.patch.set_facecolor('#0E1117')
                ax.set_facecolor('#0E1117')
                ax.tick_params(colors='white')
                ax.xaxis.label.set_color('white')
                ax.yaxis.label.set_color('white')
                ax.spines['bottom'].set_color('white')
                ax.spines['top'].set_color('white') 
                ax.spines['right'].set_color('white')
                ax.spines['left'].set_color('white')
                
                # Mevcut fiyat
                ax.axhline(current_price, color="cyan", linestyle="--", alpha=0.7, label=f"Mevcut: {current_price:.2f}")

                # Plot VWAP if available
                if "vwap" in subset.columns:
                    ax.plot(subset.index, subset["vwap"], label="VWAP (24h)", color="gold", linewidth=1.5, linestyle="-.")
                
                # Seviyeler
                for lvl, prob in final_levels:
                    color = "lime" if lvl < current_price else "red" # Destek yeşil, Direnç kırmızı
                    ax.axhline(lvl, color=color, linestyle=":", alpha=0.8)
                    ax.text(subset.index[-1], lvl, f" {lvl:.0f} ({prob:.0%})", color=color, fontsize=9, va='center')
                
                ax.legend(facecolor='#0E1117', labelcolor='white')
                ax.grid(True, alpha=0.1)
                st.pyplot(fig)
                
                # Tablo Görünümü
                st.subheader("📋 Tespit Edilen Seviyeler")
                level_data = [{"Seviye": lvl, "Dönüş Olasılığı": f"{prob:.1%}", "Tip": "Destek" if lvl < current_price else "Direnç"} for lvl, prob in final_levels]
                st.dataframe(pd.DataFrame(level_data).sort_values(by="Seviye", ascending=False), use_container_width=True)

    else:
        st.info("Lütfen sol menüden modeli eğitin.")

with col2:
    st.subheader("ℹ️ Bilgi")
    st.info("""
    **Bu araç ne yapar?**
    Bitcoin fiyatının belirli bir destek veya direnç noktasına geldiğinde **dönüş yapma olasılığını** hesaplar.
    
    **Nasıl çalışır?**
    1. Geçmiş verileri tarar.
    2. Teknik indikatörleri (RSI, ATR, MACD vb.) hesaplar.
    3. Eğitilmiş Gradient Boosting modeli ile olasılık tahmini yapar.
    """)
    
    if 'analysis_data' in st.session_state:
        df_curr = st.session_state['analysis_data']
        last_row = df_curr.iloc[-1]
        st.metric("Son Fiyat", f"${last_row['close']:.2f}")
        st.metric("RSI (14)", f"{last_row['rsi']:.1f}")
        st.metric("Fear & Greed", f"{int(last_row['fear_greed'])}")
