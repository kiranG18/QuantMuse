from quantmuse.data_service.fetchers import BinanceFetcher
import pandas as pd
pd.set_option('display.max_rows', 10)

def main():
    # Initialize fetcher (no API key required)
    fetcher = BinanceFetcher()
    
    try:
        # Get BTC current price
        btc_price = fetcher.get_current_price("BTCUSD")
        print(f"\nBTC current price: ${btc_price:,.2f}")
        
        # Get historical kline data
        df = fetcher.fetch_historical_data(
            symbol="BTCUSD",
            interval="1h"  # 1 hour kline
        )
        print("\nLast 5 records of historical data:")
        print(df.tail())
        
        # Get market depth
        depth = fetcher.get_market_depth("BTCUSD", limit=5)
        print("\nMarket depth:")
        print("Bids:", depth['bids'])
        print("Asks:", depth['asks'])
        
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main() 