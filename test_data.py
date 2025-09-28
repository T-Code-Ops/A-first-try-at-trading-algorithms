import yfinance as yf
from datetime import datetime, timedelta

# Test individual symbols
symbols_to_test = ['SPY', 'QQQ', 'TLT', 'GLD']

print("Testing Yahoo Finance data access...")
for symbol in symbols_to_test:
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period='1mo')
        if not data.empty:
            print(f"✅ {symbol}: {len(data)} days of data")
        else:
            print(f"❌ {symbol}: No data returned")
    except Exception as e:
        print(f"❌ {symbol}: Error - {str(e)}")

print("\nTesting batch download...")
try:
    data = yf.download(symbols_to_test, period='1mo', progress=False)
    if not data.empty:
        print(f"✅ Batch download: {data.shape} shape")
    else:
        print("❌ Batch download: No data")
except Exception as e:
    print(f"❌ Batch download error: {str(e)}")