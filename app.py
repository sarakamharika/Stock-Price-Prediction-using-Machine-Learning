from flask import Flask, render_template, request
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yfinance as yf
import os
from datetime import datetime, timedelta
import calendar

app = Flask(__name__)

def load_stock_data():
    today = datetime.today()
    df = yf.download("AAPL", start="2020-01-01", end=today.strftime('%Y-%m-%d'), auto_adjust=True)
    df.dropna(inplace=True)
    df['Date'] = df.index
    df['Days'] = (df['Date'] - df['Date'].min()).dt.days
    return df

@app.route("/")
def index():
    df = load_stock_data()
    X = np.array(df['Days']).reshape(-1, 1)
    y = np.array(df['Close'])
    model = LinearRegression()
    model.fit(X, y)

    forecast_days = 30
    last_day = df['Date'].max()
    future_dates = [last_day + timedelta(days=i) for i in range(1, forecast_days + 1)]
    future_days = np.array([(d - df['Date'].min()).days for d in future_dates]).reshape(-1, 1)
    future_prices = model.predict(future_days)

    if not os.path.exists("static"):
        os.makedirs("static")

    plt.figure(figsize=(12, 5))
    plt.plot(df['Date'], df['Close'], label='Historical Price', color='blue')
    plt.title("AAPL Historical Stock Price (2020–Today)")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.grid(True)
    plt.legend()
    plt.savefig("static/historical_home.png")
    plt.close()

    plt.figure(figsize=(12, 5))
    plt.plot(future_dates, future_prices, label='Forecast (Next 30 Days)', color='orange')
    plt.title("AAPL Forecast Stock Price")
    plt.xlabel("Date")
    plt.ylabel("Predicted Price (USD)")
    plt.grid(True)
    plt.legend()
    plt.savefig("static/forecast_home.png")
    plt.close()

    return render_template("index.html", historical_chart="static/historical_home.png", forecast_chart="static/forecast_home.png")

@app.route("/monthly", methods=["GET", "POST"])
def monthly():
    df = load_stock_data()
    df['Month'] = df['Date'].dt.month_name()
    df['Year'] = df['Date'].dt.year

    months = list(calendar.month_name)[1:]
    years = sorted(df['Year'].unique(), reverse=True)

    selected_month = request.form.get("selected_month")
    selected_year = request.form.get("selected_year", type=int)

    historical_chart = None
    forecast_chart = None

    if selected_month in months and selected_year in years:
        month_df = df[(df['Month'] == selected_month) & (df['Year'] == selected_year)]

        if not month_df.empty:
            month_df['Days'] = (month_df['Date'] - month_df['Date'].min()).dt.days
            X = np.array(month_df['Days']).reshape(-1, 1)
            y = np.array(month_df['Close'])
            model = LinearRegression()
            model.fit(X, y)

            forecast_days = 30
            last_day = month_df['Date'].max()
            future_dates = [last_day + timedelta(days=i) for i in range(1, forecast_days + 1)]
            future_days = np.array([(d - month_df['Date'].min()).days for d in future_dates]).reshape(-1, 1)
            future_prices = model.predict(future_days)

            # Historical chart
            plt.figure(figsize=(12, 5))
            plt.plot(month_df['Date'], month_df['Close'], label=f'{selected_month} {selected_year} Historical', color='green')
            plt.title(f"AAPL Historical Prices - {selected_month} {selected_year}")
            plt.xlabel("Date")
            plt.ylabel("Price (USD)")
            plt.grid(True)
            plt.legend()
            historical_chart = "static/monthly_historical.png"
            plt.savefig(historical_chart)
            plt.close()

            # Forecast chart
            plt.figure(figsize=(12, 5))
            plt.plot(future_dates, future_prices, label=f'{selected_month} {selected_year} Forecast', color='red')
            plt.title(f"AAPL Forecast (Next 30 Days) - Based on {selected_month} {selected_year}")
            plt.xlabel("Date")
            plt.ylabel("Predicted Price (USD)")
            plt.grid(True)
            plt.legend()
            forecast_chart = "static/monthly_forecast.png"
            plt.savefig(forecast_chart)
            plt.close()

    return render_template("monthly.html",
                           months=months,
                           years=years,
                           selected_month=selected_month,
                           selected_year=selected_year,
                           historical_chart=historical_chart,
                           forecast_chart=forecast_chart)


@app.route("/future")
def future():
    df = load_stock_data()
    X = np.array(df['Days']).reshape(-1, 1)
    y = np.array(df['Close'])
    model = LinearRegression()
    model.fit(X, y)

    forecast_days = 30
    last_day = df['Date'].max()
    future_dates = [last_day + timedelta(days=i) for i in range(1, forecast_days + 1)]
    future_days = np.array([(d - df['Date'].min()).days for d in future_dates]).reshape(-1, 1)
    future_prices = model.predict(future_days)

    plt.figure(figsize=(12, 5))
    plt.plot(future_dates, future_prices, label='Future Forecast', color='purple')
    plt.title("AAPL Stock Forecast (Next 30 Days)")
    plt.xlabel("Date")
    plt.ylabel("Predicted Price (USD)")
    plt.grid(True)
    plt.legend()
    plt.savefig("static/future_chart.png")
    plt.close()

    prediction_table = list(zip([d.strftime('%Y-%m-%d') for d in future_dates], future_prices.round(2)))
    return render_template("future.html", future_chart="static/future_chart.png", prediction_table=prediction_table)

@app.route("/future_direction", methods=["GET", "POST"])
def future_direction():
    df = load_stock_data()
    df['Return'] = df['Close'].pct_change()
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['Volatility'] = df['Return'].rolling(window=5).std()
    df['Target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)
    df['Days'] = (df['Date'] - df['Date'].min()).dt.days
    df.dropna(inplace=True)

    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA5', 'MA10', 'Volatility']
    X_class = df[features]
    y_class = df['Target']

    clf = LogisticRegression(max_iter=1000, class_weight='balanced')
    clf.fit(X_class, y_class)

    reg = LinearRegression()
    reg.fit(df[['Days']], df['Close'])

    forecast_days = 30
    last_known_date = df['Date'].iloc[-1]
    last_day_num = df['Days'].iloc[-1]
    close_list = df['Close'].values.flatten().tolist()
    return_list = df['Return'].dropna().values.flatten().tolist()

    prediction_table = []
    prediction_map = {}

    for i in range(1, forecast_days + 1):
        future_date = last_known_date + timedelta(days=i)
        day_count = last_day_num + i
        predicted_price = reg.predict(np.array([[day_count]]))[0]

        next_return = float((predicted_price - close_list[-1]) / close_list[-1])
        temp_close = close_list + [predicted_price]
        temp_return = return_list + [next_return]

        ma5 = pd.Series(temp_close[-5:]).mean() if len(temp_close) >= 5 else pd.Series(temp_close).mean()
        ma10 = pd.Series(temp_close[-10:]).mean() if len(temp_close) >= 10 else pd.Series(temp_close).mean()
        vol = pd.Series(temp_return[-5:]).std() if len(temp_return) >= 5 else 0

        est_open = predicted_price * 0.995
        est_high = predicted_price * 1.01
        est_low = predicted_price * 0.99
        est_volume = df['Volume'].iloc[-1] * (1 + np.random.uniform(-0.05, 0.05))

        feature_row = pd.DataFrame([{
            'Open': est_open,
            'High': est_high,
            'Low': est_low,
            'Close': predicted_price,
            'Volume': est_volume,
            'MA5': ma5,
            'MA10': ma10,
            'Volatility': vol
        }])

        prob_up = clf.predict_proba(feature_row)[0][1]
        direction = "Up" if prob_up >= 0.5 else "Down"

        result = (
            future_date.strftime('%Y-%m-%d'),
            round(float(predicted_price), 2),
            direction,
            round(float(prob_up) * 100, 2)
        )

        prediction_table.append(result)
        prediction_map[result[0]] = {
            "date": result[0],
            "price": result[1],
            "direction": result[2],
            "prob": result[3]
        }

        close_list.append(predicted_price)
        return_list.append(next_return)

    # Generate probability chart
    if not os.path.exists("static"):
        os.makedirs("static")
    dates = [row[0] for row in prediction_table]
    probs = [row[3] for row in prediction_table]
    plt.figure(figsize=(12, 5))
    plt.plot(dates, probs, marker='o', linestyle='-', color='blue', label='Probability (Up %)')
    plt.axhline(50, color='red', linestyle='--', label='50% Threshold')
    plt.xticks(rotation=45)
    plt.xlabel("Date")
    plt.ylabel("Probability (%)")
    plt.title("Logistic Regression Probability of Upward Movement (Next 30 Days)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("static/future_direction_probabilities.png")
    plt.close()

    selected_date = request.form.get("selected_date")
    prediction_result = prediction_map.get(selected_date) if selected_date else None

    return render_template(
        "future_direction.html",
        prediction_table=prediction_table,
        all_dates=list(prediction_map.keys()),
        selected_date=selected_date,
        prediction_result=prediction_result
    )
if __name__ == "__main__":
    app.run(debug=True)
