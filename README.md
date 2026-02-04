# 🔬 Silicon Commodity Time Series Prediction System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A comprehensive **volatility-aware** machine learning system for silicon commodity price prediction combining GARCH volatility modeling, technical indicators, regime classification, and interactive visualization.

![Dashboard Preview](silicon_analysis.png)

## 🎯 Features

- ✅ **GARCH(1,1) Volatility Model** - Predicts market uncertainty using custom implementation
- ✅ **Technical Indicators** - RSI, MA(5), MA(13), Hull Moving Average
- ✅ **Market Regime Classification** - Low/Medium/High volatility states
- ✅ **Trading Signal Generation** - Bullish/Bearish/Neutral with regime awareness
- ✅ **Signal Strength Scoring** - 0-100 confidence metric
- ✅ **Pre-Momentum Flags** - Early breakout detection system
- ✅ **30-Day Forecasting** - Price predictions with 95% confidence intervals
- ✅ **Interactive Dashboard** - Streamlit-based visualization (optional)
- ✅ **Synthetic Data Generation** - Realistic silicon price simulation

## 📊 What This System Does

This is an **end-to-end time series prediction system** that:

1. **Generates** realistic synthetic silicon commodity OHLC data
2. **Models** volatility clustering using GARCH(1,1)
3. **Classifies** market regimes based on volatility levels
4. **Calculates** technical indicators (RSI, moving averages)
5. **Generates** trading signals with confidence scores
6. **Forecasts** future prices with uncertainty quantification
7. **Visualizes** everything in comprehensive charts

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/silicon-commodity-predictor.git
cd silicon-commodity-predictor

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run complete analysis
python silicon_commodity_predictor.py
```

This will:
- Generate 500 days of synthetic silicon price data
- Fit GARCH volatility model
- Calculate all technical indicators
- Generate trading signals
- Create visualizations
- Save all outputs (CSV, JSON, PNG)

### Interactive Dashboard (Optional)

```bash
# Install Streamlit
pip install streamlit

# Launch dashboard
streamlit run silicon_commodity_predictor.py
```

## 📈 Output Files

After running the analysis, you'll get:

| File | Description |
|------|-------------|
| `silicon_data.csv` | Full dataset with OHLC, indicators, signals |
| `silicon_forecast.csv` | 30-day price forecast with confidence intervals |
| `silicon_report.json` | Summary statistics and model parameters |
| `silicon_analysis.png` | 4-panel comprehensive visualization |

## 🧮 Technical Details

### GARCH(1,1) Model

The system implements a custom GARCH(1,1) model for volatility prediction:

```
σ²ₜ = ω + α·ε²ₜ₋₁ + β·σ²ₜ₋₁
```

Where:
- **ω (omega)**: Constant term (long-run variance)
- **α (alpha)**: ARCH parameter (shock sensitivity)
- **β (beta)**: GARCH parameter (volatility persistence)

### Market Regime Classification

| Regime | Volatility Percentile | Interpretation |
|--------|----------------------|----------------|
| 🟢 **Low** | 0-25% | Stable market conditions |
| 🟡 **Medium** | 25-75% | Normal market volatility |
| 🔴 **High** | 75-100% | Crisis/stress conditions |

**Important**: Trading signals are **automatically suppressed** during High volatility regimes to prevent false signals.

### Technical Indicators

#### RSI (Relative Strength Index)
```python
RSI = 100 - (100 / (1 + RS))
where RS = Average Gains / Average Losses
```

**Interpretation**:
- RSI > 50: Bullish momentum
- RSI < 50: Bearish momentum
- RSI > 70: Overbought
- RSI < 30: Oversold

#### Moving Averages
- **MA(5)**: Fast-moving average (5-day period)
- **MA(13)**: Slow-moving average (13-day period)
- **Hull MA**: Reduced-lag weighted moving average

**Crossover Signals**:
- MA(5) crosses **above** MA(13): Bullish signal
- MA(5) crosses **below** MA(13): Bearish signal

### Trading Signal Logic

**Bullish Signal Conditions**:
```
✓ MA(5) > MA(13)
✓ RSI > 50
✓ Price > Hull MA
✓ Regime ≠ High
```

**Bearish Signal Conditions**:
```
✓ MA(5) < MA(13)
✓ RSI < 50
✓ Price < Hull MA
✓ Regime ≠ High
```

### Signal Strength Score

The system calculates a **0-100 confidence score** for each signal:

```
Strength = 0.4·RSI_score + 0.3·MA_score + 0.3·Vol_score
```

**Components**:
- **RSI Score**: Distance from neutral (50)
- **MA Score**: Separation between fast and slow MAs
- **Volatility Score**: Inverse volatility (lower vol = higher confidence)

**Classification**:
- **80-100**: Strong trend (high confidence)
- **40-80**: Weak trend (moderate confidence)
- **0-40**: No trade zone (low confidence)

## 📊 Example Output

### Console Output
```
╔════════════════════════════════════════════════════════════════════════╗
║                                                                        ║
║   VOLATILITY-AWARE SILICON COMMODITY TIME SERIES PREDICTION SYSTEM    ║
║                                                                        ║
║   GARCH + RSI + Moving Averages + Hull MA + Regime Classification     ║
║                                                                        ║
╚════════════════════════════════════════════════════════════════════════╝

======================================================================
EXECUTING FULL ANALYSIS PIPELINE
======================================================================

📊 Step 1: Generating synthetic silicon commodity data...
   ✓ Generated 500 days of OHLC data

📈 Step 2: Calculating log returns...
   ✓ Mean return: 0.002673
   ✓ Std deviation: 0.092097

🌊 Step 3: Fitting GARCH(1,1) volatility model...
   ✓ Model parameters:
     - ω (omega): 0.001061
     - α (alpha): 0.080588
     - β (beta): 0.918351

🎯 Step 4: Classifying market regimes...
   ✓ Medium: 250 days (50.0%)
   ✓ Low: 125 days (25.0%)
   ✓ High: 125 days (25.0%)

======================================================================
CURRENT MARKET STATUS
======================================================================

📅 Date: 2026-02-04
💵 Price: $218.45
🌊 Volatility: 0.0123
🎯 Regime: Low
⚡ Signal: Bullish
💪 Strength: 78.3/100
📊 RSI: 62.4

🔮 30-DAY FORECAST
======================================================================
Expected Price: $225.60
95% Confidence Interval: [$219.20, $232.00]
```

### JSON Report
```json
{
  "analysis_date": "2026-02-04 06:26:21",
  "data_points": 500,
  "current_price": 218.45,
  "current_volatility": 0.0123,
  "current_regime": "Low",
  "current_signal": "Bullish",
  "signal_strength": 78.3,
  "rsi": 62.4,
  "garch_parameters": {
    "omega": 0.001061,
    "alpha": 0.080588,
    "beta": 0.918351
  },
  "regime_distribution": {
    "Medium": 250,
    "Low": 125,
    "High": 125
  },
  "signal_distribution": {
    "Neutral": 232,
    "Suppressed": 125,
    "Bearish": 91,
    "Bullish": 52
  },
  "forecast_30d": 225.60,
  "forecast_confidence_interval": {
    "lower": 219.20,
    "upper": 232.00
  }
}
```

## 🎓 Use Cases

### ✅ Academic Research
- Time series modeling
- Volatility forecasting
- Technical analysis studies
- Machine learning projects

### ✅ Industry Applications
- Semiconductor supply chain planning
- Price risk management
- Procurement timing optimization
- Cost forecasting

### ✅ Trading Research
- Signal generation strategies
- Regime-aware risk management
- Momentum detection
- Backtesting frameworks

## 🔧 Customization

### Modify Historical Period
```python
model = SiliconCommodityPredictor(days=1000)  # Default: 500
```

### Change Forecast Horizon
```python
forecast = model.forecast_next_periods(n_periods=60)  # Default: 30
```

### Adjust Technical Indicators
Edit the parameters in `silicon_commodity_predictor.py`:
```python
# RSI period
self.calculate_rsi(period=21)  # Default: 14

# Moving average windows
self.df['MA5'] = self.df['Close'].rolling(window=10).mean()  # Change from 5
```

### Modify Regime Thresholds
```python
# In classify_regime() method
vol_25 = self.df['Volatility'].quantile(0.30)  # Stricter low threshold
vol_75 = self.df['Volatility'].quantile(0.70)  # Looser high threshold
```

## 📚 Code Structure

```
silicon_commodity_predictor.py
├── CustomGARCH                    # GARCH(1,1) volatility model
├── SiliconCommodityPredictor      # Main prediction system
│   ├── generate_synthetic_data()  # Data generation
│   ├── calculate_returns()        # Log returns
│   ├── fit_garch()               # Volatility modeling
│   ├── classify_regime()         # Regime classification
│   ├── calculate_rsi()           # RSI indicator
│   ├── calculate_moving_averages() # MA indicators
│   ├── detect_momentum_flags()   # Pre-breakout detection
│   ├── generate_signals()        # Trading signals
│   ├── calculate_signal_strength() # Confidence scoring
│   ├── forecast_next_periods()   # Price forecasting
│   ├── create_visualization()    # Chart generation
│   └── run_full_analysis()       # Complete pipeline
└── main()                         # Execution entry point
```

## 🛠️ Requirements

- Python 3.8+
- NumPy >= 1.21.0
- Pandas >= 1.3.0
- Matplotlib >= 3.4.0
- Streamlit >= 1.20.0 (optional, for dashboard)

## ⚠️ Important Notes

### Data Considerations

⚠️ **This system uses SYNTHETIC data** for educational purposes
- Not real silicon commodity prices
- For learning, research, and demonstration only
- Replace with actual data API for production use

### Model Limitations

- GARCH assumes stationary returns
- Technical indicators are lagging by nature
- Forecast uncertainty increases with horizon
- Regime classification is backward-looking
- Past performance ≠ future results

### Risk Disclaimer

**This is an educational tool, not financial advice**
- Do not use for actual trading without validation
- Synthetic data may not reflect real market conditions
- Always perform due diligence before trading
- Consult financial professionals for investment decisions

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🌟 Acknowledgments

- **GARCH Models**: Based on work by Engle (1982) and Bollerslev (1986)
- **RSI Indicator**: Developed by J. Welles Wilder (1978)
- **Hull Moving Average**: Created by Alan Hull (2005)

## 📞 Contact

For questions, issues, or suggestions:
- Open an issue on GitHub
- Email: your.email@example.com
- Twitter: @yourusername

## 🎯 Roadmap

Future enhancements:
- [ ] Real-time data integration (API connectors)
- [ ] Additional technical indicators (MACD, Bollinger Bands)
- [ ] Machine learning forecasting (LSTM, Prophet)
- [ ] Backtesting framework
- [ ] Alert system (email/SMS notifications)
- [ ] Portfolio optimization
- [ ] Multi-asset correlation analysis

---

**Built with Python, GARCH, and Technical Analysis**

*A comprehensive volatility-aware time series prediction platform for commodity markets*

⭐ **Star this repo if you find it useful!** ⭐
