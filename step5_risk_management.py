import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class RiskManager:
    """
    Dynamic risk management system with multiple protection layers
    """
    
    def __init__(self, max_portfolio_drawdown=0.15, position_stop_loss=0.08, 
                 volatility_target=0.15, max_correlation=0.8, lookback_days=63):
        
        # Risk limits
        self.max_portfolio_drawdown = max_portfolio_drawdown  # 15% max portfolio drawdown
        self.position_stop_loss = position_stop_loss          # 8% individual position stop
        self.volatility_target = volatility_target            # 15% target portfolio vol
        self.max_correlation = max_correlation                # 80% max correlation between positions
        self.lookback_days = lookback_days                   # Risk calculation window
        
        # Risk state tracking
        self.portfolio_high_water_mark = 1.0
        self.current_drawdown = 0.0
        self.risk_mode = 'NORMAL'  # NORMAL, DEFENSIVE, EMERGENCY
        
        # Position tracking for stop losses
        self.position_entry_prices = {}
        self.position_current_returns = {}
        
    def calculate_portfolio_risk_metrics(self, portfolio_weights, returns_data, close_prices):
        """
        Calculate current portfolio risk metrics
        
        Parameters:
        portfolio_weights (Series): Current portfolio weights
        returns_data (dict): Historical return data
        close_prices (DataFrame): Price data
        
        Returns:
        dict: Current risk metrics
        """
        daily_returns = returns_data['daily_returns']
        
        # Get recent returns for risk calculation
        recent_returns = daily_returns.tail(self.lookback_days)
        
        # Portfolio volatility calculation
        asset_weights = portfolio_weights.drop('CASH', errors='ignore')
        asset_weights = asset_weights[asset_weights > 0.001]  # Only meaningful positions
        
        if len(asset_weights) == 0:
            return {'portfolio_volatility': 0, 'correlation_risk': 0, 'concentration_risk': 0}
        
        # Get returns for current positions
        position_returns = recent_returns[asset_weights.index].dropna()
        
        if len(position_returns) < 10:  # Need minimum data
            estimated_vol = asset_weights.index.to_series().map(
                lambda x: returns_data['volatility_21d'].get(x, 0.15)
            ).mean()
            return {'portfolio_volatility': estimated_vol, 'correlation_risk': 0.5, 'concentration_risk': 0.5}
        
        # Calculate portfolio volatility using covariance matrix
        cov_matrix = position_returns.cov() * 252  # Annualized
        portfolio_variance = np.dot(asset_weights.values, np.dot(cov_matrix.values, asset_weights.values))
        portfolio_volatility = np.sqrt(portfolio_variance)
        
        # Correlation risk (average pairwise correlation)
        corr_matrix = position_returns.corr()
        if len(corr_matrix) > 1:
            # Get upper triangle of correlation matrix (excluding diagonal)
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
            correlations = corr_matrix.values[mask]
            avg_correlation = np.nanmean(correlations)
            max_correlation = np.nanmax(correlations)
        else:
            avg_correlation = 0
            max_correlation = 0
        
        # Concentration risk (Herfindahl index)
        concentration_risk = np.sum(asset_weights.values ** 2)
        
        risk_metrics = {
            'portfolio_volatility': portfolio_volatility,
            'avg_correlation': avg_correlation,
            'max_correlation': max_correlation,
            'concentration_risk': concentration_risk,
            'correlation_risk': avg_correlation,
            'num_positions': len(asset_weights),
            'largest_position': asset_weights.max()
        }
        
        return risk_metrics
    
    def check_stop_losses(self, current_weights, close_prices, entry_prices=None):
        """
        Check individual position stop losses
        
        Parameters:
        current_weights (Series): Current portfolio weights
        close_prices (DataFrame): Historical price data
        entry_prices (dict): Entry prices for positions (optional)
        
        Returns:
        dict: Stop loss recommendations
        """
        if close_prices.empty:
            return {'stop_triggered': [], 'position_returns': {}}
        
        current_prices = close_prices.iloc[-1]
        asset_weights = current_weights.drop('CASH', errors='ignore')
        asset_weights = asset_weights[asset_weights > 0.001]
        
        stop_loss_actions = {'stop_triggered': [], 'position_returns': {}}
        
        for symbol in asset_weights.index:
            if symbol not in current_prices:
                continue
                
            # Use entry price if provided, otherwise use price from 21 days ago
            if entry_prices and symbol in entry_prices:
                entry_price = entry_prices[symbol]
            else:
                # Estimate entry price (21 days ago or when position started)
                lookback_idx = max(0, len(close_prices) - 21)
                entry_price = close_prices[symbol].iloc[lookback_idx]
            
            current_price = current_prices[symbol]
            position_return = (current_price - entry_price) / entry_price
            
            stop_loss_actions['position_returns'][symbol] = position_return
            
            # Check stop loss trigger
            if position_return <= -self.position_stop_loss:
                stop_loss_actions['stop_triggered'].append(symbol)
                print(f"STOP LOSS TRIGGERED: {symbol} down {position_return:.2%}")
        
        return stop_loss_actions
    
    def assess_market_regime(self, returns_data, close_prices):
        """
        Assess current market regime for risk adjustment
        
        Parameters:
        returns_data (dict): Return data
        close_prices (DataFrame): Price data
        
        Returns:
        dict: Market regime assessment
        """
        daily_returns = returns_data['daily_returns']
        recent_returns = daily_returns.tail(self.lookback_days)
        
        # Market stress indicators
        if 'SPY' in recent_returns.columns:
            market_returns = recent_returns['SPY']
            
            # Volatility regime
            current_vol = market_returns.std() * np.sqrt(252)
            long_term_vol = daily_returns['SPY'].std() * np.sqrt(252)
            vol_ratio = current_vol / long_term_vol
            
            # Trend regime
            market_trend = close_prices['SPY'].iloc[-1] / close_prices['SPY'].iloc[-63] - 1  # 3-month trend
            
            # Correlation breakdown (diversification failure)
            recent_corr = recent_returns.corr()
            if len(recent_corr) > 1:
                avg_correlation = recent_corr.values[np.triu_indices_from(recent_corr.values, k=1)].mean()
            else:
                avg_correlation = 0
            
            # VIX proxy (rolling 21-day volatility)
            vix_proxy = market_returns.rolling(21).std() * np.sqrt(252)
            vix_level = vix_proxy.iloc[-1] if not vix_proxy.empty else 0.2
            
        else:
            vol_ratio = 1.0
            market_trend = 0.0
            avg_correlation = 0.5
            vix_level = 0.2
        
        # Determine market regime
        stress_score = 0
        if vol_ratio > 1.5: stress_score += 1  # High volatility
        if market_trend < -0.1: stress_score += 1  # Declining market
        if avg_correlation > 0.7: stress_score += 1  # High correlation (diversification breakdown)
        if vix_level > 0.3: stress_score += 1  # High fear
        
        if stress_score >= 3:
            regime = 'HIGH_STRESS'
        elif stress_score >= 2:
            regime = 'MODERATE_STRESS'
        else:
            regime = 'LOW_STRESS'
        
        regime_metrics = {
            'regime': regime,
            'stress_score': stress_score,
            'volatility_ratio': vol_ratio,
            'market_trend_3m': market_trend,
            'avg_correlation': avg_correlation,
            'vix_proxy': vix_level
        }
        
        return regime_metrics
    
    def apply_risk_controls(self, target_weights, current_portfolio_value, returns_data, close_prices):
        """
        Apply comprehensive risk controls to portfolio weights
        
        Parameters:
        target_weights (Series): Desired portfolio weights from signals
        current_portfolio_value (float): Current portfolio value
        returns_data (dict): Return data
        close_prices (DataFrame): Price data
        
        Returns:
        Series: Risk-adjusted portfolio weights
        dict: Risk control actions taken
        """
        print("\nApplying risk controls...")
        
        # Initialize risk actions log
        risk_actions = {
            'stops_triggered': [],
            'correlations_reduced': [],
            'volatility_scaled': False,
            'regime_adjustment': None,
            'emergency_mode': False
        }
        
        adjusted_weights = target_weights.copy()
        
        # 1. Check individual position stop losses
        stop_loss_check = self.check_stop_losses(adjusted_weights, close_prices)
        
        if stop_loss_check['stop_triggered']:
            print(f"Applying stop losses to: {stop_loss_check['stop_triggered']}")
            # Remove stopped positions
            for symbol in stop_loss_check['stop_triggered']:
                adjusted_weights[symbol] = 0
            risk_actions['stops_triggered'] = stop_loss_check['stop_triggered']
            
            # Redistribute weights
            remaining_weights = adjusted_weights[adjusted_weights > 0]
            if len(remaining_weights) > 0:
                adjusted_weights[remaining_weights.index] = remaining_weights / remaining_weights.sum()
        
        # 2. Check portfolio drawdown
        portfolio_return = (current_portfolio_value / self.initial_capital) - 1
        if portfolio_return < 0:
            current_drawdown = abs(portfolio_return)
            
            if current_drawdown > self.max_portfolio_drawdown:
                print(f"EMERGENCY: Portfolio drawdown {current_drawdown:.2%} exceeds limit {self.max_portfolio_drawdown:.2%}")
                # Emergency mode: reduce all positions by 50%
                asset_weights = adjusted_weights.drop('CASH', errors='ignore')
                adjusted_weights[asset_weights.index] = asset_weights * 0.5
                adjusted_weights['CASH'] = 1.0 - adjusted_weights.drop('CASH', errors='ignore').sum()
                risk_actions['emergency_mode'] = True
        
        # 3. Market regime adjustment
        regime_assessment = self.assess_market_regime(returns_data, close_prices)
        
        if regime_assessment['regime'] == 'HIGH_STRESS':
            print(f"HIGH STRESS regime detected (score: {regime_assessment['stress_score']})")
            # Reduce risk exposure by 30%
            asset_weights = adjusted_weights.drop('CASH', errors='ignore')
            adjusted_weights[asset_weights.index] = asset_weights * 0.7
            adjusted_weights['CASH'] = 1.0 - adjusted_weights.drop('CASH', errors='ignore').sum()
            risk_actions['regime_adjustment'] = 'REDUCED_EXPOSURE'
            
        elif regime_assessment['regime'] == 'MODERATE_STRESS':
            print(f"MODERATE STRESS regime detected (score: {regime_assessment['stress_score']})")
            # Reduce risk exposure by 15%
            asset_weights = adjusted_weights.drop('CASH', errors='ignore')
            adjusted_weights[asset_weights.index] = asset_weights * 0.85
            adjusted_weights['CASH'] = 1.0 - adjusted_weights.drop('CASH', errors='ignore').sum()
            risk_actions['regime_adjustment'] = 'SLIGHT_REDUCTION'
        
        # 4. Correlation control
        asset_weights = adjusted_weights.drop('CASH', errors='ignore')
        asset_weights = asset_weights[asset_weights > 0.001]
        
        if len(asset_weights) > 1:
            risk_metrics = self.calculate_portfolio_risk_metrics(
                adjusted_weights, returns_data, close_prices
            )
            
            if risk_metrics['max_correlation'] > self.max_correlation:
                print(f"High correlation detected: {risk_metrics['max_correlation']:.2f}")
                # Reduce position sizes to manage correlation risk
                correlation_penalty = 0.9  # Reduce exposure by 10%
                adjusted_weights[asset_weights.index] = asset_weights * correlation_penalty
                adjusted_weights['CASH'] = 1.0 - adjusted_weights.drop('CASH', errors='ignore').sum()
                risk_actions['correlations_reduced'] = True
        
        # 5. Volatility targeting
        risk_metrics = self.calculate_portfolio_risk_metrics(
            adjusted_weights, returns_data, close_prices
        )
        
        current_vol = risk_metrics['portfolio_volatility']
        if current_vol > self.volatility_target * 1.2:  # 20% tolerance
            print(f"Portfolio volatility {current_vol:.2%} exceeds target {self.volatility_target:.2%}")
            # Scale down positions to meet volatility target
            vol_scaling = self.volatility_target / current_vol
            asset_weights = adjusted_weights.drop('CASH', errors='ignore')
            adjusted_weights[asset_weights.index] = asset_weights * vol_scaling
            adjusted_weights['CASH'] = 1.0 - adjusted_weights.drop('CASH', errors='ignore').sum()
            risk_actions['volatility_scaled'] = True
        
        # Ensure weights are valid
        adjusted_weights = adjusted_weights.fillna(0)
        adjusted_weights = adjusted_weights.clip(lower=0)
        
        # Final normalization
        total_weight = adjusted_weights.sum()
        if total_weight > 1.01 or total_weight < 0.99:
            adjusted_weights = adjusted_weights / total_weight
        
        return adjusted_weights, risk_actions, risk_metrics
    
    def implement_dynamic_sizing(self, base_weights, returns_data, close_prices, 
                                confidence_level=0.95):
        """
        Implement dynamic position sizing based on current market conditions
        
        Parameters:
        base_weights (Series): Base portfolio weights
        returns_data (dict): Return data
        close_prices (DataFrame): Price data
        confidence_level (float): Confidence level for VaR calculation
        
        Returns:
        Series: Dynamically adjusted weights
        dict: Sizing adjustments made
        """
        daily_returns = returns_data['daily_returns']
        recent_returns = daily_returns.tail(self.lookback_days)
        
        sizing_adjustments = {
            'var_scaling': 1.0,
            'momentum_decay': 1.0,
            'liquidity_adjustment': 1.0
        }
        
        # 1. Value at Risk (VaR) based scaling
        if len(recent_returns) >= 20:
            # Calculate portfolio VaR
            asset_weights = base_weights.drop('CASH', errors='ignore')
            if len(asset_weights) > 0:
                portfolio_returns = (recent_returns[asset_weights.index] * asset_weights).sum(axis=1)
                var_95 = np.percentile(portfolio_returns.dropna(), (1 - confidence_level) * 100)
                
                # Scale exposure if VaR is too high (>2% daily loss)
                if var_95 < -0.02:
                    var_scaling = 0.02 / abs(var_95)
                    sizing_adjustments['var_scaling'] = var_scaling
                    print(f"VaR scaling applied: {var_scaling:.2f} (Daily VaR: {var_95:.2%})")
        
        # 2. Momentum decay detection
        if len(recent_returns) >= 21:
            # Check if momentum is weakening
            recent_10d = daily_returns.tail(10).mean()
            recent_21d = daily_returns.tail(21).mean()
            
            asset_weights = base_weights.drop('CASH', errors='ignore')
            if len(asset_weights) > 0:
                for symbol in asset_weights.index:
                    if symbol in recent_10d and symbol in recent_21d:
                        if recent_10d[symbol] < recent_21d[symbol] * 0.5:  # Momentum weakening
                            momentum_decay = 0.8  # Reduce exposure by 20%
                            sizing_adjustments['momentum_decay'] = momentum_decay
                            print(f"Momentum decay detected for {symbol}")
                            break
        
        # 3. Apply all sizing adjustments
        final_scaling = (sizing_adjustments['var_scaling'] * 
                        sizing_adjustments['momentum_decay'] * 
                        sizing_adjustments['liquidity_adjustment'])
        
        adjusted_weights = base_weights.copy()
        asset_weights = adjusted_weights.drop('CASH', errors='ignore')
        adjusted_weights[asset_weights.index] = asset_weights * final_scaling
        adjusted_weights['CASH'] = 1.0 - adjusted_weights.drop('CASH', errors='ignore').sum()
        
        return adjusted_weights, sizing_adjustments
    
    def generate_risk_adjusted_portfolio(self, portfolio_weights, returns_data, close_prices):
        """
        Apply risk management to entire portfolio history
        
        Parameters:
        portfolio_weights (DataFrame): Original portfolio weights
        returns_data (dict): Return data
        close_prices (DataFrame): Price data
        
        Returns:
        DataFrame: Risk-adjusted portfolio weights
        dict: Risk management log
        """
        print("\n=== Applying Risk Management to Portfolio History ===")
        
        risk_adjusted_weights = portfolio_weights.copy()
        risk_log = []
        daily_returns = returns_data['daily_returns']
        
        # Track portfolio value for drawdown monitoring
        portfolio_values = pd.Series(index=portfolio_weights.index, dtype=float)
        portfolio_values.iloc[0] = 1.0  # Start at 1.0
        
        for i, date in enumerate(portfolio_weights.index):
            
            if i == 0:
                continue  # Skip first day
                
            # Calculate portfolio return for previous day
            prev_date = portfolio_weights.index[i-1]
            prev_weights = risk_adjusted_weights.loc[prev_date].drop('CASH', errors='ignore')
            
            if date in daily_returns.index and len(prev_weights) > 0:
                day_returns = daily_returns.loc[date].reindex(prev_weights.index, fill_value=0)
                portfolio_return = (prev_weights * day_returns).sum()
                portfolio_values.iloc[i] = portfolio_values.iloc[i-1] * (1 + portfolio_return)
            else:
                portfolio_values.iloc[i] = portfolio_values.iloc[i-1]
            
            # Update high water mark and current drawdown
            if portfolio_values.iloc[i] > self.portfolio_high_water_mark:
                self.portfolio_high_water_mark = portfolio_values.iloc[i]
                self.current_drawdown = 0
            else:
                self.current_drawdown = (self.portfolio_high_water_mark - portfolio_values.iloc[i]) / self.portfolio_high_water_mark
            
            # Get target weights for this date
            target_weights = portfolio_weights.loc[date]
            
            # Apply risk controls
            try:
                adjusted_weights, risk_actions, risk_metrics = self.apply_risk_controls(
                    target_weights, portfolio_values.iloc[i], returns_data, 
                    close_prices.loc[:date]
                )
                
                # Apply dynamic sizing
                final_weights, sizing_adjustments = self.implement_dynamic_sizing(
                    adjusted_weights, returns_data, close_prices.loc[:date]
                )
                
                risk_adjusted_weights.loc[date] = final_weights
                
                # Log significant risk actions
                if (risk_actions['stops_triggered'] or 
                    risk_actions['emergency_mode'] or 
                    risk_actions['regime_adjustment']):
                    
                    risk_log.append({
                        'date': date,
                        'drawdown': self.current_drawdown,
                        'actions': risk_actions,
                        'portfolio_vol': risk_metrics.get('portfolio_volatility', 0),
                        'regime': risk_metrics
                    })
                
            except Exception as e:
                print(f"Risk management failed on {date}: {str(e)}")
                # Use previous day's weights as fallback
                risk_adjusted_weights.loc[date] = risk_adjusted_weights.iloc[i-1]
        
        print(f"Risk management applied: {len(risk_log)} significant interventions")
        
        return risk_adjusted_weights, risk_log, portfolio_values
    
    def compare_risk_impact(self, original_backtest, risk_adjusted_weights, 
                           returns_data, close_prices):
        """
        Compare performance before and after risk management
        
        Parameters:
        original_backtest (dict): Original backtest results
        risk_adjusted_weights (DataFrame): Risk-managed weights
        returns_data (dict): Return data
        close_prices (DataFrame): Price data
        
        Returns:
        dict: Comparison analysis
        """
        print("\n=== Comparing Risk Management Impact ===")
        
        # Run backtest on risk-adjusted portfolio
        backtester = TradingBacktester()
        risk_adjusted_backtest = backtester.run_backtest(
            risk_adjusted_weights, returns_data, close_prices
        )
        
        # Compare key metrics
        original_metrics = original_backtest['metrics']
        risk_adjusted_metrics = risk_adjusted_backtest['metrics']
        
        comparison = {
            'original_return': original_metrics['net_annualized_return'],
            'risk_adjusted_return': risk_adjusted_metrics['net_annualized_return'],
            'return_impact': risk_adjusted_metrics['net_annualized_return'] - original_metrics['net_annualized_return'],
            
            'original_sharpe': original_metrics['net_sharpe_ratio'],
            'risk_adjusted_sharpe': risk_adjusted_metrics['net_sharpe_ratio'],
            'sharpe_impact': risk_adjusted_metrics['net_sharpe_ratio'] - original_metrics['net_sharpe_ratio'],
            
            'original_max_dd': original_metrics['max_drawdown'],
            'risk_adjusted_max_dd': risk_adjusted_metrics['max_drawdown'],
            'drawdown_improvement': original_metrics['max_drawdown'] - risk_adjusted_metrics['max_drawdown'],
            
            'original_volatility': original_metrics['net_volatility'],
            'risk_adjusted_volatility': risk_adjusted_metrics['net_volatility'],
            'volatility_reduction': original_metrics['net_volatility'] - risk_adjusted_metrics['net_volatility']
        }
        
        print(f"RISK MANAGEMENT IMPACT ANALYSIS:")
        print(f"Return Impact:          {comparison['return_impact']:+.2%}")
        print(f"Sharpe Impact:          {comparison['sharpe_impact']:+.3f}")
        print(f"Max Drawdown Improvement: {comparison['drawdown_improvement']:+.2%}")
        print(f"Volatility Reduction:   {comparison['volatility_reduction']:+.2%}")
        
        # Risk-adjusted metrics are often better despite lower returns
        risk_efficiency = comparison['risk_adjusted_sharpe'] / comparison['original_sharpe'] - 1
        print(f"Risk Efficiency Gain:   {risk_efficiency:+.1%}")
        
        return comparison, risk_adjusted_backtest

# Complete integrated system with risk management
if __name__ == "__main__":
    print("=== Testing Complete System with Risk Management ===")
    
    # Initialize all components
    data_pipeline = TradingDataPipeline()
    signal_generator = MomentumSignalGenerator()
    portfolio_constructor = PortfolioConstructor(max_positions=5)
    backtester = TradingBacktester(initial_capital=100000)
    risk_manager = RiskManager(max_portfolio_drawdown=0.12, position_stop_loss=0.10)
    
    # Test with full universe
    symbols = ['SPY', 'QQQ', 'IWM', 'EFA', 'EEM', 'TLT', 'GLD', 'VNQ', 'XLF', 'XLK']
    
    # Run complete pipeline
    raw_data, returns_data, close_prices, quality_report = data_pipeline.get_market_data(
        symbols=symbols, period='4y'
    )
    
    if raw_data is not None:
        # Generate signals and base portfolio
        composite_signals, signal_components = signal_generator.generate_composite_signals(
            returns_data, close_prices
        )
        
        portfolio_weights, rebalance_dates = portfolio_constructor.generate_portfolio_history(
            composite_signals, returns_data, close_prices
        )
        
        # Run original backtest (without risk management)
        original_backtest = backtester.run_backtest(
            portfolio_weights, returns_data, close_prices
        )
        
        # Apply risk management
        risk_adjusted_weights, risk_log, portfolio_values = risk_manager.generate_risk_adjusted_portfolio(
            portfolio_weights, returns_data, close_prices
        )
        
        # Compare with and without risk management
        comparison, risk_adjusted_backtest = risk_manager.compare_risk_impact(
            original_backtest, risk_adjusted_weights, returns_data, close_prices
        )
        
        # Final comprehensive report
        print(f"\n{'='*70}")
        print(f"FINAL STRATEGY PERFORMANCE REPORT")
        print(f"{'='*70}")
        
        print(f"\nORIGINAL STRATEGY (No Risk Management):")
        print(f"  Annual Return:        {comparison['original_return']:.2%}")
        print(f"  Sharpe Ratio:         {comparison['original_sharpe']:.3f}")
        print(f"  Max Drawdown:         {comparison['original_max_dd']:.2%}")
        print(f"  Volatility:           {comparison['original_volatility']:.2%}")
        
        print(f"\nRISK-MANAGED STRATEGY:")
        print(f"  Annual Return:        {comparison['risk_adjusted_return']:.2%}")
        print(f"  Sharpe Ratio:         {comparison['risk_adjusted_sharpe']:.3f}")
        print(f"  Max Drawdown:         {comparison['risk_adjusted_max_dd']:.2%}")
        print(f"  Volatility:           {comparison['risk_adjusted_volatility']:.2%}")
        
        print(f"\nRISK MANAGEMENT VALUE-ADD:")
        print(f"  Return Impact:        {comparison['return_impact']:+.2%}")
        print(f"  Sharpe Improvement:   {comparison['sharpe_impact']:+.3f}")
        print(f"  Drawdown Reduction:   {comparison['drawdown_improvement']:+.2%}")
        print(f"  Risk Interventions:   {len(risk_log)} occasions")
        
        # Strategy recommendation
        if comparison['risk_adjusted_sharpe'] > comparison['original_sharpe']:
            print(f"\n✓ RECOMMENDATION: Use risk-managed version")
            print(f"  Superior risk-adjusted returns with better downside protection")
        else:
            print(f"\n⚠ RECOMMENDATION: Evaluate risk-return tradeoff")
            print(f"  Risk management reduces returns but may be worth it for stability")
        
        print(f"\n{'='*70}")
        
    else:
        print("Complete system test failed - no valid data")