
# Bitcoin AI Pivot Analyzer 📈

**Bitcoin AI Pivot Analyzer** is a machine learning-powered tool designed to predict dynamic support and resistance levels (Smart Levels) for cryptocurrencies. Unlike traditional technical analysis, this system calculates the **probability of a reversal** at specific price points using trained Gradient Boosting models.

<!-- You can add a screenshot here if you have one. Example: ![Screenshot](assets/screenshot.png) -->

## 🚀 Key Features

*   **AI-Driven Analysis:** Uses `GradientBoostingClassifier` and `RandomForest` to predict pivot points.
*   **Smart Levels:** Identifies support/resistance levels with calculated reversal probabilities.
*   **Technical Indicators:** Automatically calculates RSI, MACD, ATR, Bollinger Bands, and VWAP.
*   **Fear & Greed Index:** Integrates market sentiment analysis into the prediction model.
*   **Streamlit UI:** Interactive web interface for real-time analysis and visualization.
*   **Multi-Coin Support:** Capable of analyzing various cryptocurrencies (default: BTC).

## 🛠️ Tech Stack

*   **Language:** Python 3.8+
*   **Interface:** Streamlit
*   **Machine Learning:** Scikit-learn, XGBoost
*   **Data Processing:** Pandas, NumPy
*   **Visualization:** Matplotlib
*   **Technical Analysis:** `ta` library (Technical Analysis Library)

## 📦 Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/YOUR_USERNAME/bitcoin-ai-pivot-analyzer.git
    cd bitcoin-ai-pivot-analyzer
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## ▶️ Usage

1.  **Run the application:**
    ```bash
    streamlit run app.py
    ```

2.  **Open your browser:**
    The app will typically run at `http://localhost:8501`.

3.  **Train & Analyze:**
    *   Use the sidebar to select a coin (e.g., BTC).
    *   Click **"Train Model"** to fetch data and train the AI.
    *   Once trained, use the **"Run Analysis"** button to see the chart with predicted Smart Levels.

## 📂 Project Structure

*   `app.py`: Main Streamlit application entry point.
*   `src/`: Source code for data loading, feature engineering, and model training.
    *   `data_loader.py`: Fetches crypto data from APIs.
    *   `features.py`: Calculates technical indicators.
    *   `train.py`: Handles model training and persistence.
    *   `analysis.py`: Core logic for calculating Smart Levels.
*   `models/`: Directory where trained models are saved.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
