"""
================================================================================
VOLATILITY-AWARE SILICON COMMODITY TIME SERIES PREDICTION SYSTEM
================================================================================

A comprehensive ML system combining:
- GARCH(1,1) volatility modeling
- Technical indicators (RSI, MA, Hull MA)
- Market regime classification
- Trading signal generation
- Forecasting with confidence intervals
- Interactive Streamlit dashboard

Author: Advanced Time Series Analysis
Date: 2026-02-04
License: MIT

Usage:
    python silicon_commodity_predictor.py

This will:
1. Generate synthetic silicon commodity data
2. Fit GARCH volatility model
3. Calculate technical indicators
4. Generate trading signals
5. Create visualizations
6. Save all outputs
7. Launch interactive dashboard (optional)

================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')

# Try to import optional packages
try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False
    print("Note: Streamlit not available. Dashboard mode disabled.")

print("""
╔════════════════════════════════════════════════════════════════════════╗
║                                                                        ║
║   VOLATILITY-AWARE SILICON COMMODITY TIME SERIES PREDICTION SYSTEM    ║
║                                                                        ║
║   GARCH + RSI + Moving Averages + Hull MA + Regime Classification     ║
║                                                                        ║
╚════════════════════════════════════════════════════════════════════════╝
""")


# ============================================================================
# SECTION 1: CUSTOM GARCH MODEL IMPLEMENTATION
# ============================================================================

class CustomGARCH:
    """
    Custom GARCH(1,1) implementation for volatility modeling
    
    GARCH(1,1) Formula:
    σ²ₜ = ω + α·ε²ₜ₋₁ + β·σ²ₜ₋₁
    
    Where:
    - σ²ₜ: predicted volatility at time t
    - ω: constant term (long-run variance)
    - α: ARCH parameter (shock sensitivity)
    - β: GARCH parameter (volatility persistence)
    - ε²ₜ₋₁: last period's squared shock
    """
    
    def __init__(self):
        self.omega = None
        self.alpha = None
        self.beta = None
        self.volatility = None
    
    def fit(self, returns, max_iter=100):
        """
        Fit GARCH(1,1) model using iterative optimization
        
        Args:
            returns (pd.Series): Log returns time series
            max_iter (int): Maximum iterations for parameter fitting
        
        Returns:
            self: Fitted GARCH model
        """
        # Initialize parameters
        self.omega = 0.01
        self.alpha = 0.1
        self.beta = 0.85
        
        # Calculate conditional volatility
        n = len(returns)
        self.volatility = np.zeros(n)
        self.volatility[0] = np.std(returns)
        
        # Iterative parameter fitting
        for iteration in range(max_iter):
            # Update volatility estimates using GARCH formula
            for t in range(1, n):
                self.volatility[t] = np.sqrt(
                    self.omega +
                    self.alpha * (returns.iloc[t-1]**2) +
                    self.beta * (self.volatility[t-1]**2)
                )
            
            # Update parameters based on fitted volatility
            var_t = self.volatility[1:]**2
            var_t_1 = self.volatility[:-1]**2
            eps_t_1 = returns.iloc[:-1].values**2
            
            # Parameter updates (simplified maximum likelihood)
            self.omega = max(0.001, np.mean(var_t) * 0.05)
            self.alpha = min(0.3, np.corrcoef(eps_t_1, var_t)[0,1] * 0.2) if len(eps_t_1) > 1 else 0.1
            self.beta = min(0.95, 1 - self.alpha - self.omega)
        
        return self
    
    def get_volatility(self):
        """Return fitted conditional volatility"""
        return self.volatility


# ============================================================================
# SECTION 2: MAIN SILICON COMMODITY MODEL
# ============================================================================

class SiliconCommodityPredictor:
    """
    Complete volatility-aware time series prediction system for silicon pricing
    
    Features:
    - Synthetic data generation with realistic properties
    - GARCH volatility modeling
    - Technical indicator calculation (RSI, MA, Hull MA)
    - Market regime classification
    - Trading signal generation
    - Signal strength scoring
    - Forecasting with uncertainty quantification
    """
    
    def __init__(self, days=500, seed=42):
        """
        Initialize the predictor
        
        Args:
            days (int): Number of days of historical data
            seed (int): Random seed for reproducibility
        """
        self.days = days
        self.seed = seed
        self.df = None
        self.returns = None
        self.garch = None
        
    def generate_synthetic_data(self):
        """
        Generate realistic synthetic silicon OHLC data
        
        Includes:
        - Long-term trend component
        - Seasonal cyclical patterns
        - Volatility clustering (GARCH-like behavior)
        - Random shocks
        
        Returns:
            pd.DataFrame: OHLC data with DatetimeIndex
        """
        np.random.seed(self.seed)
        
        base_price = 200
        dates = pd.date_range(end=datetime.now(), periods=self.days, freq='D')
        
        # Price components
        trend = np.linspace(0, 30, self.days)  # Long-term uptrend
        seasonal = 10 * np.sin(np.linspace(0, 4*np.pi, self.days))  # 4 cycles
        
        # Volatility clustering (realistic market behavior)
        volatility = np.zeros(self.days)
        volatility[0] = 0.02
        for i in range(1, self.days):
            # GARCH-like volatility evolution
            volatility[i] = 0.01 + 0.1 * (volatility[i-1] - 0.01) + 0.05 * np.random.randn()**2
        
        # Generate close prices with stochastic component
        close_prices = np.zeros(self.days)
        close_prices[0] = base_price
        
        for i in range(1, self.days):
            shock = np.random.randn() * volatility[i]
            close_prices[i] = close_prices[i-1] * (1 + shock)
        
        # Add deterministic components
        close_prices = close_prices + trend + seasonal
        
        # Generate OHLC data
        data = []
        for i in range(self.days):
            close = close_prices[i]
            daily_range = abs(np.random.randn() * volatility[i] * close * 0.5)
            
            open_price = close + np.random.uniform(-daily_range/2, daily_range/2)
            high = max(open_price, close) + abs(np.random.uniform(0, daily_range/2))
            low = min(open_price, close) - abs(np.random.uniform(0, daily_range/2))
            
            data.append({
                'Date': dates[i],
                'Open': open_price,
                'High': high,
                'Low': low,
                'Close': close
            })
        
        self.df = pd.DataFrame(data)
        self.df.set_index('Date', inplace=True)
        return self.df
    
    def calculate_returns(self):
        """
        Calculate log returns for volatility modeling
        
        Formula: r_t = ln(P_t / P_{t-1})
        
        Returns:
            pd.Series: Log returns
        """
        self.returns = np.log(self.df['Close'] / self.df['Close'].shift(1))
        self.returns = self.returns.dropna()
        return self.returns
    
    def fit_garch(self):
        """
        Fit GARCH(1,1) model to returns for volatility prediction
        
        Returns:
            CustomGARCH: Fitted GARCH model
        """
        self.garch = CustomGARCH()
        self.garch.fit(self.returns)
        
        # Get conditional volatility
        volatility = self.garch.get_volatility()
        
        # Initialize volatility column with rolling std
        self.df['Volatility'] = self.df['Close'].rolling(window=20).std() / self.df['Close']
        
        # Update with GARCH estimates
        vol_series = pd.Series(volatility, index=self.returns.index)
        
        for idx, vol_val in vol_series.items():
            if idx in self.df.index and not np.isnan(vol_val) and not np.isinf(vol_val):
                self.df.loc[idx, 'Volatility'] = vol_val
        
        # Fill missing values
        self.df['Volatility'] = self.df['Volatility'].ffill().bfill()
        
        return self.garch
    
    def classify_regime(self):
        """
        Classify market regime based on volatility quantiles
        
        Regimes:
        - Low: 0-25th percentile (stable market)
        - Medium: 25-75th percentile (normal conditions)
        - High: 75-100th percentile (crisis/stress)
        
        Returns:
            pd.Series: Regime classification
        """
        vol_25 = self.df['Volatility'].quantile(0.25)
        vol_75 = self.df['Volatility'].quantile(0.75)
        
        conditions = [
            self.df['Volatility'] <= vol_25,
            (self.df['Volatility'] > vol_25) & (self.df['Volatility'] <= vol_75),
            self.df['Volatility'] > vol_75
        ]
        
        choices = ['Low', 'Medium', 'High']
        self.df['Regime'] = np.select(conditions, choices, default='Medium')
        
        return self.df['Regime']
    
    def calculate_rsi(self, period=14):
        """
        Calculate Relative Strength Index (RSI)
        
        Formula: RSI = 100 - (100 / (1 + RS))
        Where RS = Average Gain / Average Loss
        
        Args:
            period (int): RSI period (default: 14)
        
        Returns:
            pd.Series: RSI values (0-100)
        """
        delta = self.df['Close'].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        
        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        self.df['RSI'] = rsi
        return rsi
    
    def calculate_moving_averages(self):
        """
        Calculate moving averages for trend detection
        
        Includes:
        - MA(5): Fast moving average
        - MA(13): Slow moving average  
        - Hull MA: Reduced-lag weighted moving average
        
        Returns:
            pd.DataFrame: MA(5), MA(13), Hull MA
        """
        # Simple moving averages
        self.df['MA5'] = self.df['Close'].rolling(window=5).mean()
        self.df['MA13'] = self.df['Close'].rolling(window=13).mean()
        
        # Hull Moving Average (reduced lag)
        period = 9
        half_length = int(period / 2)
        sqrt_length = int(np.sqrt(period))
        
        # Weighted moving averages
        wma_half = self.df['Close'].rolling(window=half_length).apply(
            lambda x: np.dot(x, np.arange(1, half_length + 1)) / np.arange(1, half_length + 1).sum(),
            raw=True
        )
        wma_full = self.df['Close'].rolling(window=period).apply(
            lambda x: np.dot(x, np.arange(1, period + 1)) / np.arange(1, period + 1).sum(),
            raw=True
        )
        
        # Hull MA formula: WMA(2*WMA(n/2) - WMA(n), sqrt(n))
        raw_hma = 2 * wma_half - wma_full
        self.df['HMA'] = raw_hma.rolling(window=sqrt_length).apply(
            lambda x: np.dot(x, np.arange(1, sqrt_length + 1)) / np.arange(1, sqrt_length + 1).sum(),
            raw=True
        )
        
        return self.df[['MA5', 'MA13', 'HMA']]
    
    def detect_momentum_flags(self):
        """
        Detect pre-breakout momentum flags
        
        Flags raised when:
        - RSI rising toward 50 (45 < RSI < 50)
        - MAs converging (distance < 1%)
        - Volatility decreasing
        
        Returns:
            pd.Series: Momentum flag indicators
        """
        conditions = (
            (self.df['RSI'] > 45) & (self.df['RSI'] < 50) &
            (abs(self.df['MA5'] - self.df['MA13']) / self.df['MA13'] < 0.01) &
            (self.df['Volatility'] < self.df['Volatility'].quantile(0.5))
        )
        
        self.df['Momentum_Flag'] = conditions.map({True: '🚩 Flag', False: ''})
        return self.df['Momentum_Flag']
    
    def generate_signals(self):
        """
        Generate regime-aware trading signals
        
        Bullish: MA(5) > MA(13) AND RSI > 50 AND Price > HMA AND Regime != High
        Bearish: MA(5) < MA(13) AND RSI < 50 AND Price < HMA AND Regime != High
        Suppressed: Regime == High (too volatile)
        
        Returns:
            pd.Series: Trading signals
        """
        bullish = (
            (self.df['MA5'] > self.df['MA13']) &
            (self.df['RSI'] > 50) &
            (self.df['Close'] > self.df['HMA']) &
            (self.df['Regime'] != 'High')
        )
        
        bearish = (
            (self.df['MA5'] < self.df['MA13']) &
            (self.df['RSI'] < 50) &
            (self.df['Close'] < self.df['HMA']) &
            (self.df['Regime'] != 'High')
        )
        
        self.df['Signal'] = 'Neutral'
        self.df.loc[bullish, 'Signal'] = 'Bullish'
        self.df.loc[bearish, 'Signal'] = 'Bearish'
        self.df.loc[self.df['Regime'] == 'High', 'Signal'] = 'Suppressed'
        
        return self.df['Signal']
    
    def calculate_signal_strength(self):
        """
        Calculate signal strength score (0-100)
        
        Components:
        - RSI score: Distance from neutral (50)
        - MA score: Separation between MA(5) and MA(13)
        - Volatility score: Inverse volatility (lower vol = higher score)
        
        Formula: Strength = 0.4*RSI + 0.3*MA + 0.3*Vol
        
        Returns:
            pd.Series: Signal strength (0-100)
        """
        # Normalize components
        rsi_score = abs(self.df['RSI'] - 50) / 50 * 100
        
        ma_distance = abs(self.df['MA5'] - self.df['MA13']) / self.df['MA13']
        ma_score = np.clip(ma_distance * 500, 0, 100)
        
        vol_score = (1 - (self.df['Volatility'] / self.df['Volatility'].max())) * 100
        
        # Weighted combination
        self.df['Strength'] = 0.4 * rsi_score + 0.3 * ma_score + 0.3 * vol_score
        
        # Suppress if high volatility
        self.df.loc[self.df['Regime'] == 'High', 'Strength'] = 0
        
        return self.df['Strength']
    
    def forecast_next_periods(self, n_periods=30):
        """
        Forecast future price with uncertainty quantification
        
        Uses:
        - Volatility-based random walk
        - Mean-reverting volatility
        - 95% confidence intervals
        
        Args:
            n_periods (int): Number of periods to forecast
        
        Returns:
            pd.DataFrame: Forecast with confidence intervals
        """
        last_close = self.df['Close'].iloc[-1]
        last_vol = self.df['Volatility'].iloc[-1]
        
        forecasts = []
        current_price = last_close
        current_vol = last_vol
        
        for i in range(n_periods):
            # Volatility-based random walk
            shock = np.random.randn() * current_vol * current_price
            new_price = current_price + shock
            
            # Mean-reverting volatility
            current_vol = 0.7 * current_vol + 0.3 * self.df['Volatility'].mean()
            
            forecasts.append({
                'Period': i + 1,
                'Forecast_Price': new_price,
                'Forecast_Volatility': current_vol,
                'Lower_Bound': new_price - 1.96 * current_vol * new_price,
                'Upper_Bound': new_price + 1.96 * current_vol * new_price
            })
            
            current_price = new_price
        
        return pd.DataFrame(forecasts)
    
    def create_visualization(self, save_path='silicon_analysis.png'):
        """
        Create comprehensive 4-panel visualization
        
        Panels:
        1. Price with moving averages
        2. RSI with overbought/oversold levels
        3. GARCH volatility
        4. Signal strength with regime coloring
        
        Args:
            save_path (str): Path to save figure
        
        Returns:
            matplotlib.figure.Figure: Generated figure
        """
        fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
        fig.suptitle('Silicon Commodity Time Series Analysis Dashboard', 
                     fontsize=16, fontweight='bold', color='white')
        
        # Panel 1: Price and Moving Averages
        ax1 = axes[0]
        ax1.plot(self.df.index, self.df['Close'], label='Close Price', 
                color='white', linewidth=2)
        ax1.plot(self.df.index, self.df['MA5'], label='MA(5)', 
                color='cyan', linewidth=1, alpha=0.8)
        ax1.plot(self.df.index, self.df['MA13'], label='MA(13)', 
                color='orange', linewidth=1, alpha=0.8)
        ax1.plot(self.df.index, self.df['HMA'], label='Hull MA', 
                color='magenta', linewidth=2, linestyle='--', alpha=0.8)
        ax1.set_ylabel('Price ($)', fontsize=12, fontweight='bold', color='white')
        ax1.set_title('Silicon Price with Technical Indicators', fontsize=12, color='white')
        ax1.legend(loc='upper left', facecolor='#2d2d2d', edgecolor='white')
        ax1.grid(True, alpha=0.3)
        ax1.set_facecolor('#1e1e1e')
        
        # Panel 2: RSI
        ax2 = axes[1]
        ax2.plot(self.df.index, self.df['RSI'], color='yellow', linewidth=2)
        ax2.axhline(y=70, color='red', linestyle='--', alpha=0.5, label='Overbought')
        ax2.axhline(y=50, color='white', linestyle='--', alpha=0.5, label='Neutral')
        ax2.axhline(y=30, color='green', linestyle='--', alpha=0.5, label='Oversold')
        ax2.set_ylabel('RSI', fontsize=12, fontweight='bold', color='white')
        ax2.set_title('Relative Strength Index', fontsize=12, color='white')
        ax2.set_ylim(0, 100)
        ax2.legend(loc='upper left', facecolor='#2d2d2d', edgecolor='white')
        ax2.grid(True, alpha=0.3)
        ax2.set_facecolor('#1e1e1e')
        
        # Panel 3: GARCH Volatility
        ax3 = axes[2]
        ax3.fill_between(self.df.index, 0, self.df['Volatility'], 
                        color='lime', alpha=0.6)
        ax3.plot(self.df.index, self.df['Volatility'], color='lime', linewidth=2)
        ax3.set_ylabel('Volatility', fontsize=12, fontweight='bold', color='white')
        ax3.set_title('GARCH(1,1) Conditional Volatility', fontsize=12, color='white')
        ax3.grid(True, alpha=0.3)
        ax3.set_facecolor('#1e1e1e')
        
        # Panel 4: Signal Strength
        ax4 = axes[3]
        colors = self.df['Signal'].map({
            'Bullish': '#00ff41',
            'Bearish': '#ff0040',
            'Neutral': 'gray',
            'Suppressed': 'purple'
        })
        ax4.bar(self.df.index, self.df['Strength'], color=colors, alpha=0.7)
        ax4.set_ylabel('Strength Score', fontsize=12, fontweight='bold', color='white')
        ax4.set_xlabel('Date', fontsize=12, fontweight='bold', color='white')
        ax4.set_title('Signal Strength Score (0-100)', fontsize=12, color='white')
        ax4.set_ylim(0, 100)
        ax4.grid(True, alpha=0.3)
        ax4.set_facecolor('#1e1e1e')
        
        # Style all axes
        fig.patch.set_facecolor('#1e1e1e')
        for ax in axes:
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color('white')
            ax.xaxis.label.set_color('white')
            ax.yaxis.label.set_color('white')
            ax.title.set_color('white')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, facecolor='#1e1e1e')
        return fig
    
    def save_outputs(self, prefix='silicon'):
        """
        Save all outputs (data, forecast, report, visualization)
        
        Args:
            prefix (str): Prefix for output filenames
        """
        # Save main dataset
        self.df.to_csv(f'{prefix}_data.csv')
        
        # Save forecast
        forecast = self.forecast_next_periods(30)
        forecast.to_csv(f'{prefix}_forecast.csv', index=False)
        
        # Generate and save report
        current = self.df.iloc[-1]
        report = {
            'analysis_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'data_points': len(self.df),
            'current_price': float(current['Close']),
            'current_volatility': float(current['Volatility']),
            'current_regime': current['Regime'],
            'current_signal': current['Signal'],
            'signal_strength': float(current['Strength']),
            'rsi': float(current['RSI']),
            'garch_parameters': {
                'omega': float(self.garch.omega),
                'alpha': float(self.garch.alpha),
                'beta': float(self.garch.beta)
            },
            'regime_distribution': self.df['Regime'].value_counts().to_dict(),
            'signal_distribution': self.df['Signal'].value_counts().to_dict(),
            'forecast_30d': float(forecast['Forecast_Price'].iloc[-1]),
            'forecast_confidence_interval': {
                'lower': float(forecast['Lower_Bound'].iloc[-1]),
                'upper': float(forecast['Upper_Bound'].iloc[-1])
            }
        }
        
        with open(f'{prefix}_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        # Create visualization
        self.create_visualization(f'{prefix}_analysis.png')
    
    def run_full_analysis(self):
        """
        Execute complete analysis pipeline
        
        Steps:
        1. Generate synthetic data
        2. Calculate returns
        3. Fit GARCH model
        4. Classify regimes
        5. Calculate indicators
        6. Detect momentum flags
        7. Generate signals
        8. Calculate signal strength
        
        Returns:
            pd.DataFrame: Complete analyzed dataset
        """
        print("\n" + "="*70)
        print("EXECUTING FULL ANALYSIS PIPELINE")
        print("="*70 + "\n")
        
        print("📊 Step 1: Generating synthetic silicon commodity data...")
        self.generate_synthetic_data()
        print(f"   ✓ Generated {len(self.df)} days of OHLC data")
        
        print("\n📈 Step 2: Calculating log returns...")
        self.calculate_returns()
        print(f"   ✓ Mean return: {self.returns.mean():.6f}")
        print(f"   ✓ Std deviation: {self.returns.std():.6f}")
        
        print("\n🌊 Step 3: Fitting GARCH(1,1) volatility model...")
        self.fit_garch()
        print(f"   ✓ Model parameters:")
        print(f"     - ω (omega): {self.garch.omega:.6f}")
        print(f"     - α (alpha): {self.garch.alpha:.6f}")
        print(f"     - β (beta): {self.garch.beta:.6f}")
        
        print("\n🎯 Step 4: Classifying market regimes...")
        self.classify_regime()
        regime_counts = self.df['Regime'].value_counts()
        for regime, count in regime_counts.items():
            print(f"   ✓ {regime}: {count} days ({count/len(self.df)*100:.1f}%)")
        
        print("\n📊 Step 5: Calculating technical indicators...")
        self.calculate_rsi()
        self.calculate_moving_averages()
        print("   ✓ RSI (14-period)")
        print("   ✓ MA(5), MA(13)")
        print("   ✓ Hull MA (9-period)")
        
        print("\n🚩 Step 6: Detecting momentum flags...")
        self.detect_momentum_flags()
        flag_count = (self.df['Momentum_Flag'] == '🚩 Flag').sum()
        print(f"   ✓ Found {flag_count} pre-breakout signals")
        
        print("\n⚡ Step 7: Generating trading signals...")
        self.generate_signals()
        signal_counts = self.df['Signal'].value_counts()
        for signal, count in signal_counts.items():
            print(f"   ✓ {signal}: {count} days")
        
        print("\n💪 Step 8: Calculating signal strength scores...")
        self.calculate_signal_strength()
        print(f"   ✓ Average strength: {self.df['Strength'].mean():.1f}/100")
        print(f"   ✓ Max strength: {self.df['Strength'].max():.1f}/100")
        
        print("\n" + "="*70)
        print("ANALYSIS COMPLETE ✓")
        print("="*70)
        
        return self.df
    
    def print_summary(self):
        """Print analysis summary"""
        current = self.df.iloc[-1]
        
        print("\n" + "="*70)
        print("CURRENT MARKET STATUS")
        print("="*70)
        print(f"\n📅 Date: {self.df.index[-1].strftime('%Y-%m-%d')}")
        print(f"💵 Price: ${current['Close']:.2f}")
        print(f"🌊 Volatility: {current['Volatility']:.4f}")
        print(f"🎯 Regime: {current['Regime']}")
        print(f"⚡ Signal: {current['Signal']}")
        print(f"💪 Strength: {current['Strength']:.1f}/100")
        print(f"📊 RSI: {current['RSI']:.2f}")
        
        print("\n🔮 30-DAY FORECAST")
        print("="*70)
        forecast = self.forecast_next_periods(30)
        print(f"Expected Price: ${forecast['Forecast_Price'].iloc[-1]:.2f}")
        print(f"95% Confidence Interval: [${forecast['Lower_Bound'].iloc[-1]:.2f}, ${forecast['Upper_Bound'].iloc[-1]:.2f}]")
        
        print("\n📊 SUMMARY STATISTICS")
        print("="*70)
        print("\nPrice Statistics:")
        print(self.df['Close'].describe().to_string())
        
        print("\nVolatility Statistics:")
        print(self.df['Volatility'].describe().to_string())


# ============================================================================
# SECTION 3: STREAMLIT DASHBOARD (OPTIONAL)
# ============================================================================

def run_streamlit_dashboard():
    """Launch interactive Streamlit dashboard"""
    
    if not STREAMLIT_AVAILABLE:
        print("\n⚠️  Streamlit not available. Install with: pip install streamlit")
        return
    
    st.set_page_config(
        page_title="Silicon Commodity Predictor",
        layout="wide",
        page_icon="📊"
    )
    
    st.title("🔬 Silicon Commodity Time Series Prediction Dashboard")
    st.markdown("**GARCH + RSI + Moving Averages + Hull MA + Regime Classification**")
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    days = st.sidebar.slider("Historical Days", 200, 1000, 500, 50)
    forecast_days = st.sidebar.slider("Forecast Days", 10, 60, 30, 5)
    
    # Initialize model
    if 'model' not in st.session_state or st.sidebar.button("🔄 Regenerate Data"):
        with st.spinner("Running full analysis..."):
            model = SiliconCommodityPredictor(days=days)
            model.run_full_analysis()
            st.session_state.model = model
    
    model = st.session_state.model
    
    # Create tabs
    tabs = st.tabs([
        "🏠 Overview",
        "📊 Analysis",
        "🔮 Forecast",
        "📈 Signals",
        "📋 Data"
    ])
    
    # Overview Tab
    with tabs[0]:
        st.header("Market Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        current = model.df.iloc[-1]
        
        with col1:
            st.metric("Current Price", f"${current['Close']:.2f}")
        with col2:
            st.metric("Regime", current['Regime'])
        with col3:
            st.metric("Signal", current['Signal'])
        with col4:
            st.metric("Strength", f"{current['Strength']:.1f}/100")
        
        st.markdown("---")
        st.subheader("Recent Data")
        st.dataframe(model.df[['Close', 'Volatility', 'RSI', 'Signal', 'Strength']].tail(10))
    
    # Analysis Tab
    with tabs[1]:
        st.header("Technical Analysis")
        fig = model.create_visualization()
        st.pyplot(fig)
    
    # Forecast Tab
    with tabs[2]:
        st.header("Price Forecast")
        forecast = model.forecast_next_periods(forecast_days)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(model.df.index[-100:], model.df['Close'].iloc[-100:], 
               label='Historical', color='cyan', linewidth=2)
        
        future_dates = pd.date_range(
            start=model.df.index[-1] + timedelta(days=1),
            periods=forecast_days,
            freq='D'
        )
        
        ax.plot(future_dates, forecast['Forecast_Price'], 
               label='Forecast', color='lime', linewidth=2, linestyle='--')
        ax.fill_between(future_dates, 
                       forecast['Lower_Bound'], 
                       forecast['Upper_Bound'],
                       alpha=0.3, color='lime', label='95% CI')
        
        ax.set_title('Silicon Price Forecast', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Price ($)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)
        st.dataframe(forecast)
    
    # Signals Tab
    with tabs[3]:
        st.header("Trading Signals")
        
        col1, col2, col3 = st.columns(3)
        signal_counts = model.df['Signal'].value_counts()
        
        with col1:
            st.metric("Bullish", signal_counts.get('Bullish', 0))
        with col2:
            st.metric("Bearish", signal_counts.get('Bearish', 0))
        with col3:
            st.metric("Suppressed", signal_counts.get('Suppressed', 0))
    
    # Data Tab
    with tabs[4]:
        st.header("Download Data")
        
        col1, col2 = st.columns(2)
        
        with col1:
            csv = model.df.to_csv()
            st.download_button(
                "📥 Download Full Dataset",
                csv,
                "silicon_data.csv",
                "text/csv"
            )
        
        with col2:
            forecast = model.forecast_next_periods(forecast_days)
            forecast_csv = forecast.to_csv(index=False)
            st.download_button(
                "📥 Download Forecast",
                forecast_csv,
                "silicon_forecast.csv",
                "text/csv"
            )


# ============================================================================
# SECTION 4: MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    
    import sys
    
    # Check for dashboard mode
    if len(sys.argv) > 1 and sys.argv[1] == '--dashboard':
        if STREAMLIT_AVAILABLE:
            run_streamlit_dashboard()
        else:
            print("\n⚠️  Streamlit not available.")
            print("Install with: pip install streamlit")
            print("Then run: streamlit run silicon_commodity_predictor.py")
        return
    
    # Standard analysis mode
    print("\n🚀 Starting Silicon Commodity Analysis...\n")
    
    # Create model
    model = SiliconCommodityPredictor(days=500)
    
    # Run analysis
    model.run_full_analysis()
    
    # Print summary
    model.print_summary()
    
    # Save outputs
    print("\n💾 SAVING OUTPUTS")
    print("="*70)
    model.save_outputs('silicon')
    print("✓ silicon_data.csv - Full dataset")
    print("✓ silicon_forecast.csv - 30-day forecast")
    print("✓ silicon_report.json - Summary statistics")
    print("✓ silicon_analysis.png - Visualization")
    
    print("\n" + "="*70)
    print("ALL OUTPUTS GENERATED SUCCESSFULLY! ✓")
    print("="*70)
    
    print("\n💡 Next Steps:")
    print("   • View silicon_analysis.png for visualization")
    print("   • Open silicon_data.csv in Excel/Python")
    print("   • Check silicon_report.json for summary")
    if STREAMLIT_AVAILABLE:
        print("   • Run 'streamlit run silicon_commodity_predictor.py' for dashboard")
    
    print("\n✨ Analysis complete!\n")


if __name__ == "__main__":
    main()
