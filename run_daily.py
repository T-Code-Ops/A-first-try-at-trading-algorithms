"""
Daily execution script for live trading
"""
import schedule
import time
from datetime import datetime
from main_trading_system import AlgorithmicTradingSystem
import logging

# Setup logging
logging.basicConfig(
    filename='logs/trading_system.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def daily_analysis():
    """Run daily analysis and generate recommendations"""
    try:
        print(f"Running daily analysis at {datetime.now()}")
        
        system = AlgorithmicTradingSystem()
        recommendations = system.get_current_recommendations()
        
        if recommendations is not None:
            print("Current Recommendations:")
            print(recommendations)
            
            # Save to file
            timestamp = datetime.now().strftime('%Y%m%d')
            recommendations.to_csv(f'results/recommendations_{timestamp}.csv')
            
            logging.info(f"Daily analysis completed: {len(recommendations)} recommendations")
        else:
            logging.error("Daily analysis failed - no recommendations generated")
            
    except Exception as e:
        logging.error(f"Daily analysis failed: {str(e)}")
        print(f"Error: {str(e)}")

# Schedule daily runs (market open time)
schedule.every().monday.at("09:00").do(daily_analysis)
schedule.every().tuesday.at("09:00").do(daily_analysis)
schedule.every().wednesday.at("09:00").do(daily_analysis)
schedule.every().thursday.at("09:00").do(daily_analysis)
schedule.every().friday.at("09:00").do(daily_analysis)

if __name__ == "__main__":
    print("Trading system scheduler started...")
    print("Scheduled to run weekdays at 9:00 AM")
    
    # Run once immediately for testing
    daily_analysis()
    
    # Keep running
    while True:
        schedule.run_pending()
        time.sleep(60)  # Check every minute