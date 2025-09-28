# Trading System Configuration

# Data Settings
DEFAULT_SYMBOLS = [
    'SPY',   # S&P 500
    'QQQ',   # NASDAQ 100
    'IWM',   # Russell 2000
    'EFA',   # EAFE International
    'EEM',   # Emerging Markets
    'TLT',   # 20+ Year Treasury
    'GLD',   # Gold
    'VNQ',   # Real Estate
    'XLF',   # Financial Sector
    'XLK',   # Technology Sector
    'XLE',   # Energy Sector
    'XLV',   # Healthcare Sector
]

# Signal Parameters
SIGNAL_WEIGHTS = {
    'price_momentum': 0.30,
    'risk_adjusted_momentum': 0.25,
    'relative_strength': 0.25,
    'trend_consistency': 0.20
}

# Portfolio Parameters
MAX_POSITIONS = 5
MIN_SIGNAL_THRESHOLD = 0.6
MAX_POSITION_SIZE = 0.3
REBALANCE_FREQUENCY = 21  # Days
TARGET_VOLATILITY = 0.15

# Risk Management
MAX_PORTFOLIO_DRAWDOWN = 0.15
POSITION_STOP_LOSS = 0.08
MAX_CORRELATION = 0.8

# Trading Costs
TRANSACTION_COST = 0.001  # 0.1%
COMMISSION_PER_TRADE = 1.0  # $1
SLIPPAGE = 0.0005  # 0.05%

# Backtesting
INITIAL_CAPITAL = 100000
LOOKBACK_PERIOD = '5y'