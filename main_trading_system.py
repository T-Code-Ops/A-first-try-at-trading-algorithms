"""
Main algorithmic trading system
Integrates all components for complete strategy execution
"""

from step1_data_pipeline import TradingDataPipeline
from step2_signal_generation import MomentumSignalGenerator
from step3_portfolio_construction import PortfolioConstructor
from step4_backtesting_framework import TradingBacktester
from step5_risk_management import RiskManager
import config
import pandas as pd
from datetime import datetime

class AlgorithmicTradingSystem:
    def __init__(self):
        self.data_pipeline = TradingDataPipeline()
        self.signal_generator = MomentumSignalGenerator()
        self.portfolio_constructor = PortfolioConstructor(
            max_positions=config.MAX_POSITIONS,
            min_signal_threshold=config.MIN_SIGNAL_THRESHOLD,
            max_position_size=config.MAX_POSITION_SIZE
        )
        self.backtester = TradingBacktester(
            initial_capital=config.INITIAL_CAPITAL,
            transaction_cost=config.TRANSACTION_COST,
            commission_per_trade=config.COMMISSION_PER_TRADE,
            slippage=config.SLIPPAGE
        )
        self.risk_manager = RiskManager(
            max_portfolio_drawdown=config.MAX_PORTFOLIO_DRAWDOWN,
            position_stop_loss=config.POSITION_STOP_LOSS,
            max_correlation=config.MAX_CORRELATION
        )
    
    def run_complete_backtest(self, symbols=None, period='3y'):
        """Run complete system backtest"""
        if symbols is None:
            symbols = config.DEFAULT_SYMBOLS
        
        print(f"Running complete backtest for {len(symbols)} symbols over {period}")
        
        # Step 1: Data
        raw_data, returns_data, close_prices, quality_report = self.data_pipeline.get_market_data(
            symbols=symbols, period=period
        )
        
        if raw_data is None:
            return None
        
        # Step 2: Signals
        composite_signals, signal_components = self.signal_generator.generate_composite_signals(
            returns_data, close_prices
        )
        
        # Step 3: Portfolio
        portfolio_weights, rebalance_dates = self.portfolio_constructor.generate_portfolio_history(
            composite_signals, returns_data, close_prices
        )
        
        # Step 4: Backtest (no risk management)
        original_backtest = self.backtester.run_backtest(
            portfolio_weights, returns_data, close_prices
        )
        
        # Step 5: Risk Management
        risk_adjusted_weights, risk_log, portfolio_values = self.risk_manager.generate_risk_adjusted_portfolio(
            portfolio_weights, returns_data, close_prices
        )
        
        # Final risk-managed backtest
        final_backtest = self.backtester.run_backtest(
            risk_adjusted_weights, returns_data, close_prices
        )
        
        # Generate comprehensive analysis
        final_analysis = self.backtester.generate_performance_report(
            final_backtest, signal_components
        )
        
        return {
            'data_quality': quality_report,
            'signals': signal_components,
            'original_backtest': original_backtest,
            'risk_adjusted_backtest': final_backtest,
            'risk_log': risk_log,
            'final_analysis': final_analysis,
            'current_positions': risk_adjusted_weights.iloc[-1]
        }
    
    def get_current_recommendations(self, symbols=None):
        """Get current trading recommendations"""
        if symbols is None:
            symbols = config.DEFAULT_SYMBOLS
        
        # Get recent data
        raw_data, returns_data, close_prices, _ = self.data_pipeline.get_market_data(
            symbols=symbols, period='2y'
        )
        
        if raw_data is None:
            return None
        
        # Generate current signals
        composite_signals, _ = self.signal_generator.generate_composite_signals(
            returns_data, close_prices
        )
        
        # Get current rankings
        current_rankings = self.signal_generator.get_current_rankings(
            composite_signals, top_n=config.MAX_POSITIONS
        )
        
        return current_rankings

if __name__ == "__main__":
    # Initialize system
    trading_system = AlgorithmicTradingSystem()
    
    # Run complete backtest
    results = trading_system.run_complete_backtest()
    
    if results:
        print(f"\nSystem test completed successfully!")
        print(f"Current top recommendations:")
        current_recs = trading_system.get_current_recommendations()
        print(current_recs)
    else:
        print("System test failed")