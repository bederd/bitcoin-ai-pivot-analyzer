import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit, RandomizedSearchCV, ParameterSampler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, AdaBoostClassifier
import xgboost as xgb
from sklearn.metrics import classification_report, f1_score
import joblib
import os
import time
from scipy import stats

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def get_model_path(symbol):
    return os.path.join(MODEL_DIR, f"model_{symbol.upper()}.pkl")

FEATURES = [
    "close", "volume_from", "volume_to", "touch_count",
    "rsi", "atr",
    "macd", "macd_signal", "fear_greed",
    "fib_distance", "near_fib",
    "dist_to_vwap", "relative_volume"
]

# EXPERT KNOWLEDGE (Golden Features)
# These features are forced to be included regardless of IC score.
GOLDEN_FEATURES = ["relative_volume", "touch_count"]

TARGET = "pivot_reversal"

def calculate_information_coefficient(signal, forward_returns):
    """
    Calculate IC between signal and forward returns.
    Source: VibeshipSpawner/quantitative-research
    """
    # Align and drop NaN
    aligned = pd.concat([signal, forward_returns], axis=1).dropna()
    if aligned.empty:
        return {'ic': 0, 'p_value': 1.0}
        
    signal_clean = aligned.iloc[:, 0]
    returns_clean = aligned.iloc[:, 1]
    
    # Spearman Rank Correlation (Robust to outliers/non-linear)
    ic, p_value = stats.spearmanr(signal_clean, returns_clean)
    return {'ic': ic, 'p_value': p_value}

def analyze_features_financially(df, features):
    """
    Features'ın finansal bilime göre (IC) analizini yapar ve 
    istatistiksel olarak anlamlı olanları seçer.
    """
    print("\n🔬 FİNANSAL BİLİM (QUANTITATIVE RESEARCH) ANALİZİ BAŞLIYOR...")
    print("   Misyon: 'Backtest yalan söylemez, ama Feature'lar gürültülü olabilir.'")
    print("   Yöntem: Information Coefficient (IC) ve Spearman Rank Korelasyonu")
    
    # Calculate forward returns (prediction target for alpha)
    # Gelecek dönem kapanış değişimi
    forward_returns = df['close'].pct_change().shift(-1)
    
    analysis_results = []
    
    for feature in features:
        if feature not in df.columns:
            continue
            
        signal = df[feature]
        res = calculate_information_coefficient(signal, forward_returns)
        
        analysis_results.append({
            'Feature': feature,
            'IC': res['ic'],
            'Abs_IC': abs(res['ic']),
            'p_value': res['p_value']
        })
        
    results_df = pd.DataFrame(analysis_results).sort_values(by='Abs_IC', ascending=False)
    
    print("\n📊 Özellik Önem Sıralaması (IC Bazlı):")
    # Simple print format
    print(results_df[['Feature', 'IC', 'p_value']].to_string(index=False, float_format="%.4f"))
    
    # Filter features: significant (p < 0.05) and meaningful IC (> 0.01)
    # Crypto markets are noisy, 0.01 IC is a common threshold for 'some signal'.
    valid_features = results_df[
        (results_df['p_value'] < 0.05) & 
        (results_df['Abs_IC'] > 0.01)
    ]['Feature'].tolist()
    
    # --- EXPERT OVERRIDE ---
    print(f"\n🧠 UZMAN MÜDAHALESİ (Golden Features): {GOLDEN_FEATURES}")
    for gf in GOLDEN_FEATURES:
        if gf in features and gf not in valid_features:
            print(f"   ⚠️ '{gf}' istatistiksel olarak zayıf olsa da ZORLA EKLENİYOR (Finansal Mantık).")
            valid_features.append(gf)
    
    print(f"\n✅ Seçilen 'Mantıklı' Özellikler ({len(valid_features)}/{len(features)}):")
    print(valid_features)
    
    if len(valid_features) == 0:
        print("⚠️ UYARI: Hiçbir özellik istatistiksel olarak anlamlı bulunamadı (p<0.05). Tüm özellikler güvenli modda kullanılacak.")
        return features
        
    return valid_features

def optimize_with_financial_logic(estimator_class, param_grid, X, y, n_iter=10, cv_splits=3):
    """
    Custom optimization loop that evaluates hyperparameters based on:
    1. F1 Score (Validation Performance)
    2. Logic Score (Rank of Golden Features)
    3. Stability Score (Consistency of Feature Importance across folds)
    
    Composite = (F1 * 0.5) + (Logic * 0.3) + (Stability * 0.2)
    """
    tscv = TimeSeriesSplit(n_splits=cv_splits)
    param_list = list(ParameterSampler(param_grid, n_iter=n_iter, random_state=42))
    
    best_composite_score = -999
    best_params = None
    best_metrics = {}
    
    print(f"      debug: Starting optimization with {len(param_list)} interactions...")
    
    for params in param_list:
        cv_f1_scores = []
        feature_impact_folds = [] # Store importances for each fold to check stability
        
        # Cross-validation loop
        for train_idx, val_idx in tscv.split(X):
            X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
            y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]
            
            try:
                model = estimator_class(**params)
                if "random_state" in model.get_params():
                    model.set_params(random_state=42)
                    
                model.fit(X_fold_train, y_fold_train)
                y_pred = model.predict(X_fold_val)
                cv_f1_scores.append(f1_score(y_fold_val, y_pred, zero_division=0))
                
                # Capture Feature Importance for this fold
                if hasattr(model, "feature_importances_"):
                    importances = model.feature_importances_
                    feat_imp_dict = dict(zip(X.columns, importances))
                    feature_impact_folds.append(feat_imp_dict)
                else:
                    feature_impact_folds.append({})
                    
            except Exception as e:
                # print(f"Error in CV: {e}") 
                pass
        
        if not cv_f1_scores: continue

        # 1. Performance Metric
        avg_f1 = np.mean(cv_f1_scores)
        
        # 2. Logic Metric (Rank Based) & 3. Stability Metric
        logic_scores = []
        stability_penalty = 0.0
        
        if feature_impact_folds and len(feature_impact_folds) > 0:
            # Average importance across folds for Ranking
            avg_importances = {}
            for col in X.columns:
                vals = [fold.get(col, 0) for fold in feature_impact_folds]
                avg_importances[col] = np.mean(vals)
                # Penalty: Standard deviation of importance (instability)
                if col in GOLDEN_FEATURES:
                    stability_penalty += np.std(vals)
            
            # Sort to get Ranks
            sorted_feats = sorted(avg_importances.items(), key=lambda x: x[1], reverse=True)
            ranks = {k: i+1 for i, (k, v) in enumerate(sorted_feats)}
            
            # Logic Score Calculation: Sum(1/Rank) for Golden Features
            # Best case: Golden features are #1 and #2. Score = 1/1 + 1/2 = 1.5
            rank_score_sum = 0
            for gf in GOLDEN_FEATURES:
                rank = ranks.get(gf, 99) # 99 if missing
                rank_score_sum += (1.0 / rank)
            
            # Normalize: Max possible is roughly 1.5 (if 2 golden features). 
            # We want scale 0-1.
            logic_score_raw = rank_score_sum / 2.0 # Divide by approx max
            logic_score_final = min(1.0, logic_score_raw)
            
            # Stability Score (1.0 = Perfectly Stable, 0.0 = Very Unstable)
            # Penalty is sum of std devs. If sum is 0.1, score is 0.9.
            stability_score = max(0.0, 1.0 - stability_penalty*5) # Multiply penalty to be strict
            
        else:
            logic_score_final = 0.0
            stability_score = 0.0

        # Composite Score
        # F1: 50%, Logic: 30%, Stability: 20%
        composite = (avg_f1 * 0.5) + (logic_score_final * 0.3) + (stability_score * 0.2)
        
        if composite > best_composite_score:
            best_composite_score = composite
            best_params = params
            best_metrics = {
                'f1': avg_f1, 
                'logic': logic_score_final, 
                'stability': stability_score,
                'score': composite
            }

    if best_params:
        final_model = estimator_class(**best_params)
        if "random_state" in final_model.get_params():
            final_model.set_params(random_state=42)
        final_model.fit(X, y)
        return final_model, best_metrics
        
    return None, None

def train_model(df, mode="fast", symbol="BTC"):
    """
    Modeli eğitir ve kaydeder.
    mode: 'fast' (Tek model) veya 'advanced' (AutoML + Tuning + Finansal Analiz)
    """
    print(f"Model eğitimi başlıyor... Mod: {mode}, Symbol: {symbol}")
    
    # ... (rest of logic) ...
    # We need to preserve the internal logic, just changing the save/print parts at the end
    
    X = df[FEATURES]
    y = df[TARGET]
    
    # Train-test split (Shuffle=False is critical for time series!)
    X_train_full, X_test_full, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    model = None
    
    if mode == "fast":
        model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        model.fit(X_train_full, y_train)
        print("⚡ Hızlı eğitim tamamlandı (GradientBoosting).")
        
    elif mode == "advanced":
        print("🧠 Gelişmiş Mod: Finansal Mantık Tabanlı Hiperparametre Optimizasyonu...")

        # 1. SMART DATA SELECTION
        from src.data_selection import select_training_data, calculate_market_regime
        
        train_full = pd.concat([X_train_full, y_train], axis=1)
        
        full_regimes = calculate_market_regime(df)
        current_regime = full_regimes.iloc[-24:].mode()[0] if not full_regimes.iloc[-24:].dropna().empty else "Chop"
        print(f"   ➤ Algılanan Piyasa Rejimi: {current_regime.upper()}")
        
        train_regimes = calculate_market_regime(train_full)
        is_relevant = train_regimes == current_regime
        # Keep 100% of relevant, 30% of others
        keep_mask = is_relevant | (np.random.rand(len(train_regimes)) < 0.3)
        train_optimized = train_full[keep_mask]
        print(f"   ➤ Optimize Edilen Eğitim Seti: {len(train_optimized)} / {len(train_full)} (Rejim: {current_regime})")
        
        X_train_opt = train_optimized[FEATURES]
        y_train_opt = train_optimized[TARGET]
        
        X_train = X_train_opt.sort_index()
        y_train = y_train_opt.sort_index()
        
        # 2. FINANCIAL FEATURE SELECTION
        study_df = df.loc[X_train_full.index].copy()
        selected_features = analyze_features_financially(study_df, FEATURES)
        
        X_train = X_train[selected_features]
        X_test = X_test_full[selected_features]
        
        # 3. LOGIC-AWARE MODEL SELECTION & TUNING
        models_to_test = [
            {
                "name": "XGBoost",
                "estimator_class": xgb.XGBClassifier,
                "params": {
                    "n_estimators": [100, 300, 500],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "max_depth": [3, 5, 7],
                    "subsample": [0.6, 0.8, 1.0],
                    "colsample_bytree": [0.6, 0.8, 1.0]
                }
            },
            {
                "name": "GradientBoosting",
                "estimator_class": GradientBoostingClassifier,
                "params": {
                    "n_estimators": [100, 270, 500],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "max_depth": [3, 4, 5],
                    "subsample": [0.5, 0.7, 1.0]
                }
            },
            {
                "name": "RandomForest",
                "estimator_class": RandomForestClassifier,
                "params": {
                    "n_estimators": [100, 300, 500],
                    "max_depth": [None, 10, 20],
                    "min_samples_split": [2, 5, 10]
                }
            }
        ]
        
        model_results = []
        
        for m in models_to_test:
            print(f"🔍 Optimizasyon Yapılıyor: {m['name']} (Logic-Aware)...")
            start_t = time.time()
            
            best_model, metrics = optimize_with_financial_logic(
                m["estimator_class"], 
                m["params"], 
                X_train, 
                y_train, 
                n_iter=5 # Keep small for speed in demo
            )
            
            if best_model:
                print(f"   ➤ {m['name']} -> F1: {metrics['f1']:.4f} | Mantık Skoru: {metrics['logic']:.2f} | Skor: {metrics['score']:.4f}")
                model_results.append({
                    "name": m["name"],
                    "model": best_model,
                    "score": metrics['score'],
                    "f1": metrics['f1'],
                    "logic": metrics['logic']
                })
            else:
                print(f"   ❌ {m['name']} optimizasyonu başarısız.")
            
        # Select Winner
        best_result = max(model_results, key=lambda x: x["score"])
        best_overall_model = best_result["model"]
        best_name = best_result["name"]
        
        print(f"\n🏆 KAZANAN MODEL: {best_name}")
        print(f"   (F1: {best_result['f1']:.4f}, Mantık Uyumu: {best_result['logic']:.2f})")
        model = best_overall_model

    # Final Test (Ensure we use correct features if filtered)
    if mode == "advanced" and 'selected_features' in locals():
         y_pred = model.predict(X_test_full[selected_features])
    else:
         y_pred = model.predict(X_test_full)

    test_score = f1_score(y_test, y_pred)
    
    print(f"✅ Final Test Skoru (F1): {test_score:.4f}")
    print(classification_report(y_test, y_pred))
    
    model_path = get_model_path(symbol)
    joblib.dump(model, model_path)
    print(f"Model kaydedildi: {model_path}")
    return model

def load_model(symbol="BTC"):
    """
    Kaydedilmiş modeli yükler.
    """
    model_path = get_model_path(symbol)
    if os.path.exists(model_path):
        return joblib.load(model_path)
    else:
        print(f"Model dosyası bulunamadı ({model_path}). Lütfen önce modeli eğitin.")
        return None
