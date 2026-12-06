import os
import json
import logging
from datetime import datetime, time
from zoneinfo import ZoneInfo

import requests
import pandas as pd
import numpy as np
import yfinance as yf


# ==================================================
# CONFIGURATION
# ==================================================

IST = ZoneInfo("Asia/Kolkata")

NIFTY500_URL = (
    "https://www.niftyindices.com/IndexConstituent/"
    "ind_nifty500list.csv"
)

RSI_PERIOD = 14
HISTORY_PERIOD = "2y"

APPS_SCRIPT_URL = os.environ.get("APPS_SCRIPT_URL", "")
API_TOKEN = os.environ.get("API_TOKEN", "")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger(__name__)


# ==================================================
# GOOGLE SHEETS TABS
# ==================================================

TABS = {
    "Bullish Class A": [],
    "Bullish Class B": [],
    "Bullish Class C": [],
    "Bearish Class A": [],
    "Bearish Class B": [],
    "Bearish Class C": [],
}

ERRORS = []


# ==================================================
# RSI CALCULATION
# ==================================================

def calculate_rsi(close, period=14):

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0),
        100
    )

    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss > 0),
        0
    )

    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss == 0),
        50
    )

    return rsi


# ==================================================
# GET NIFTY 500 STOCK LIST
# ==================================================

def get_nifty500_stocks():

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/csv,*/*",
        "Referer": "https://www.niftyindices.com/"
    }

    response = requests.get(
        NIFTY500_URL,
        headers=headers,
        timeout=30
    )

    response.raise_for_status()

    from io import StringIO

    stocks = pd.read_csv(
        StringIO(response.text)
    )

    if "Symbol" not in stocks.columns:
        raise ValueError(
            "NIFTY 500 CSV में Symbol column नहीं मिला"
        )

    symbols = (
        stocks["Symbol"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    symbols = [
        s for s in symbols
        if s and s.lower() != "nan"
    ]

    if not symbols:
        raise ValueError("NIFTY 500 stock list खाली है")

    logger.info(
        "NIFTY 500 Stocks Found: %s",
        len(symbols)
    )

    return symbols


# ==================================================
# DOWNLOAD ALL STOCK DATA
# ==================================================

def download_market_data(symbols):

    tickers = [
        symbol + ".NS"
        for symbol in symbols
    ]

    logger.info(
        "Downloading data for %s stocks",
        len(tickers)
    )

    data = yf.download(
        tickers=tickers,
        period=HISTORY_PERIOD,
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        threads=True,
        progress=False,
        timeout=60
    )

    if data is None or data.empty:
        raise ValueError("Yahoo Finance से कोई Data नहीं मिला")

    return data


# ==================================================
# EXTRACT INDIVIDUAL STOCK DATA
# ==================================================

def extract_stock_data(all_data, symbol):

    ticker = symbol + ".NS"

    if isinstance(all_data.columns, pd.MultiIndex):

        available = all_data.columns.get_level_values(0)

        if ticker not in available:
            raise ValueError("Stock data उपलब्ध नहीं है")

        df = all_data[ticker].copy()

    else:
        df = all_data.copy()

    required = ["Open", "High", "Low", "Close"]

    for column in required:
        if column not in df.columns:
            raise ValueError(
                f"{column} column missing"
            )

    df = df[required].copy()

    df = df.dropna(subset=["High", "Low", "Close"])

    df = df[~df.index.duplicated(keep="last")]

    df = df.sort_index()

    if df.empty:
        raise ValueError("Stock history खाली है")

    return df


# ==================================================
# REMOVE INCOMPLETE DAILY CANDLE
# ==================================================

def remove_incomplete_candle(df):

    now = datetime.now(IST)

    today = now.date()

    dates = pd.to_datetime(df.index).date

    # Market close से पहले आज की Candle इस्तेमाल नहीं होगी
    if now.time() < time(15, 35):

        df = df[
            [d < today for d in dates]
        ]

    else:

        df = df[
            [d <= today for d in dates]
        ]

    return df


# ==================================================
# IDENTIFY SWING LOWS AND SWING HIGHS
# ==================================================

def find_swing_points(df):

    swing_lows = []
    swing_highs = []

    lows = df["Low"].values
    highs = df["High"].values

    # 1 Left + 1 Right Candle
    for i in range(1, len(df) - 1):

        current_low = lows[i]
        previous_low = lows[i - 1]
        next_low = lows[i + 1]

        current_high = highs[i]
        previous_high = highs[i - 1]
        next_high = highs[i + 1]

        # Swing Low
        if (
            current_low < previous_low
            and current_low < next_low
        ):
            swing_lows.append(i)

        # Swing High
        if (
            current_high > previous_high
            and current_high > next_high
        ):
            swing_highs.append(i)

    return swing_lows, swing_highs


# ==================================================
# BULLISH DIVERGENCE CLASSIFICATION
# ==================================================

def detect_bullish(df, swing_lows, symbol):

    if len(swing_lows) < 2:
        return

    # Latest two Swing Lows
    point_a = swing_lows[-2]
    point_b = swing_lows[-1]

    price_a = float(df["Low"].iloc[point_a])
    price_b = float(df["Low"].iloc[point_b])

    rsi_a = float(df["RSI"].iloc[point_a])
    rsi_b = float(df["RSI"].iloc[point_b])

    signal_class = None

    # Class A: Lower Low + Higher RSI Low
    if price_b < price_a and rsi_b > rsi_a:

        signal_class = "A"

    # Class B: Equal Low + Higher RSI Low
    elif price_b == price_a and rsi_b > rsi_a:

        signal_class = "B"

    # Class C: Lower Low + Equal RSI Low
    elif price_b < price_a and rsi_b == rsi_a:

        signal_class = "C"

    if signal_class is None:
        return

    add_signal(
        direction="Bullish",
        signal_class=signal_class,
        symbol=symbol,
        df=df
    )


# ==================================================
# BEARISH DIVERGENCE CLASSIFICATION
# ==================================================

def detect_bearish(df, swing_highs, symbol):

    if len(swing_highs) < 2:
        return

    # Latest two Swing Highs
    point_a = swing_highs[-2]
    point_b = swing_highs[-1]

    price_a = float(df["High"].iloc[point_a])
    price_b = float(df["High"].iloc[point_b])

    rsi_a = float(df["RSI"].iloc[point_a])
    rsi_b = float(df["RSI"].iloc[point_b])

    signal_class = None

    # Class A: Higher High + Lower RSI High
    if price_b > price_a and rsi_b < rsi_a:

        signal_class = "A"

    # Class B: Equal High + Lower RSI High
    elif price_b == price_a and rsi_b < rsi_a:

        signal_class = "B"

    # Class C: Higher High + Equal RSI High
    elif price_b > price_a and rsi_b == rsi_a:

        signal_class = "C"

    if signal_class is None:
        return

    add_signal(
        direction="Bearish",
        signal_class=signal_class,
        symbol=symbol,
        df=df
    )


# ==================================================
# ADD SIGNAL TO OUTPUT
# ==================================================

def add_signal(direction, signal_class, symbol, df):

    cmp = float(df["Close"].iloc[-1])

    signal_date = pd.Timestamp(
        df.index[-1]
    ).strftime("%d-%m-%Y")

    chart_formula = (
        '=HYPERLINK('
        f'"https://in.tradingview.com/chart/?symbol=NSE%3A{symbol}",'
        '"CHART")'
    )

    row = {
        "Date": signal_date,
        "Symbol": symbol,
        "Class": signal_class,
        "CMP": round(cmp, 2),
        "TradingView": chart_formula
    }

    if direction == "Bullish":

        google_ticker = "NSE:" + symbol

        last_week_high_formula = (
            f'=MAX(INDEX(GOOGLEFINANCE("{google_ticker}",'
            '"high",TODAY()-WEEKDAY(TODAY(),2)-6,'
            'TODAY()-WEEKDAY(TODAY(),2)),,2))'
        )

        cmp_to_high_formula = (
            '=IFERROR((D2/E2-1)*100,"")'
        )

        row["Last Week High Formula"] = (
            last_week_high_formula
        )

        row["CMP to Last Week High Formula"] = (
            cmp_to_high_formula
        )

    tab_name = f"{direction} Class {signal_class}"

    TABS[tab_name].append(row)


# ==================================================
# SCAN ONE STOCK
# ==================================================

def scan_stock(all_data, symbol):

    try:

        df = extract_stock_data(
            all_data,
            symbol
        )

        df = remove_incomplete_candle(df)

        if len(df) < 50:
            raise ValueError("Insufficient daily history")

        df["RSI"] = calculate_rsi(
            df["Close"],
            RSI_PERIOD
        )

        df = df.dropna(subset=["RSI"])

        if len(df) < 5:
            raise ValueError("RSI history insufficient")

        swing_lows, swing_highs = find_swing_points(df)

        detect_bullish(
            df,
            swing_lows,
            symbol
        )

        detect_bearish(
            df,
            swing_highs,
            symbol
        )

    except Exception as error:

        logger.error(
            "%s : %s",
            symbol,
            str(error)
        )

        ERRORS.append({
            "Symbol": symbol,
            "Error": str(error)
        })


# ==================================================
# SEND DATA TO GOOGLE APPS SCRIPT
# ==================================================

def send_to_google_sheets():

    if not APPS_SCRIPT_URL:
        raise ValueError("APPS_SCRIPT_URL Secret missing")

    if not API_TOKEN:
        raise ValueError("API_TOKEN Secret missing")

    now = datetime.now(IST)

    payload = {
        "token": API_TOKEN,

        "scan_date": now.strftime("%d-%m-%Y"),

        "timezone": "Asia/Kolkata",

        "results": TABS,

        "errors": ERRORS,

        "status": {
            "Scan Date": now.strftime("%d-%m-%Y"),
            "Scan Time IST": now.strftime("%H:%M:%S"),
            "Total Stocks": TOTAL_STOCKS,
            "Scanned Stocks": SCANNED_STOCKS,
            "Bullish Signals": sum(
                len(TABS[f"Bullish Class {c}"])
                for c in ["A", "B", "C"]
            ),
            "Bearish Signals": sum(
                len(TABS[f"Bearish Class {c}"])
                for c in ["A", "B", "C"]
            ),
            "Errors": len(ERRORS),
            "Status": "Completed"
        }
    }

    response = requests.post(
        APPS_SCRIPT_URL,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    try:
        result = response.json()
    except ValueError:
        result = {"response": response.text}

    logger.info(
        "Google Sheets Response: %s",
        result
    )

    return result


# ==================================================
# MAIN SCANNER
# ==================================================

TOTAL_STOCKS = 0
SCANNED_STOCKS = 0


def main():

    global TOTAL_STOCKS
    global SCANNED_STOCKS

    logger.info("NIFTY 500 DIVERGENCE SCANNER STARTED")

    # Step 1: Get NIFTY 500 stocks
    symbols = get_nifty500_stocks()

    TOTAL_STOCKS = len(symbols)

    # Step 2: Download data
    all_data = download_market_data(symbols)

    # Step 3: Scan all stocks
    for symbol in symbols:

        scan_stock(
            all_data,
            symbol
        )

        SCANNED_STOCKS += 1

    # Step 4: Send results
    send_to_google_sheets()

    logger.info(
        "SCANNER COMPLETED | Stocks: %s | Errors: %s",
        SCANNED_STOCKS,
        len(ERRORS)
    )


if __name__ == "__main__":

    main()
