import numpy as np
import pandas as pd
import yfinance as yf


etfs = ['SPY', 'QQQ', 'IWM']
historical_data = yf.download(etfs, start='2004-01-01', end='2024-02-28')
tickers = ['AAPL', 'MSFT', 'AMZN', 'GOOGL', 'GOOG', 'TSLA', 'NVDA', 'SPY', 'IWM', 'DIA']

start_date = pd.to_datetime('2014-01-01')
end_date = pd.to_datetime('2024-02-24')
data = yf.download(tickers, start=start_date, end=end_date)['Close']
benchmarks = yf.download(['SPY', 'IWM', 'DIA'], start=start_date, end=end_date)['Close']
# Reset the index of the benchmarks DataFrame to avoid key errors
benchmarks = benchmarks.reset_index()

# Calculate the weights for an equal-weighted portfolio
weights = np.ones(len(tickers)) / len(tickers)

# Calculate the annualized volatility (standard deviation) using the trailing 3-months
volatility = data.rolling(window=63).std() * np.sqrt(252)
annualized_volatility = volatility.iloc[-1]

# Calculate the beta against SPY, IWM, and DIA using the trailing 12-months
betas = []
for i, ticker in enumerate(tickers):
    benchmark = benchmarks.loc[benchmarks['Date'].apply(lambda x: x.strftime('%Y-%m-%d')) == ticker, :]
    if not benchmark.empty:
        returns = data[ticker].pct_change()
        benchmark_returns = benchmark['Close'].pct_change()
        covariance = np.cov(returns, benchmark_returns, ddof=0)
        variance = np.var(returns, ddof=0)
        beta = covariance[0, 1] / variance
        betas.append(beta)
    else:
        betas.append(np.nan)
beta_spy = next((b for b, t in zip(betas, tickers) if t == 'SPY'), np.nan)
beta_iwm = next((b for b, t in zip(betas, tickers) if t == 'IWM'), np.nan)
beta_dia = next((b for b, t in zip(betas, tickers) if t == 'DIA'), np.nan)

# Calculate the average weekly drawdown and maximum weekly drawdown
weekly_returns = data.pct_change().rolling(window=5).mean()
high_prices = data.rolling(window=52).max()
low_prices = data.rolling(window=52).min()
drawdowns = (high_prices - data) / high_prices
average_weekly_drawdown = drawdowns.rolling(window=5).mean().iloc[-1]
maximum_weekly_drawdown = drawdowns.rolling(window=52).min().iloc[-1]

# Calculate the total return and annualized total return using the trailing 10-years
total_return = (data.iloc[-1] / data.iloc[0]) - 1
annualized_total_return = (1 + total_return) ** (252/len(data)) - 1

# Create the risk analysis table
risk_analysis = pd.DataFrame({
    'Ticker': tickers,
    'Portfolio Weight': weights,
    'Annualized Volatility': annualized_volatility,
    'Max Drawdown': maximum_weekly_drawdown,
    'Beta against SPY': beta_spy,
    'Beta against IWM': beta_iwm,
    'Beta against DIA': beta_dia,
    'Average Weekly Drawdown': average_weekly_drawdown,
    'Total Return': total_return,
    'Annualized Total Return': annualized_total_return
})
# Display the risk analysis table with the requested columns and apply color
constituent_risk_analysis = risk_analysis[[
    'Ticker',
    'Portfolio Weight',
    'Annualized Volatility',
    'Beta against SPY',
    'Average Weekly Drawdown',
    'Total Return',
    'Annualized Total Return'
]]
# Apply color to the table


def apply_color(val):
    if val < 0:
        color = 'red'
    elif val > 0:
        color = 'green'
    else:
        color = 'black'
    return 'color: %s' % color


styled_risk_analysis = constituent_risk_analysis.style.applymap(apply_color, subset=['Annualized Volatility', 'Beta against SPY', 'Average Weekly Drawdown', 'Total Return', 'Annualized Total Return'])

# Display the styled risk analysis table
print(styled_risk_analysis)

# Calculate the returns for each ETF


# Define the ETFs you want to analyze
# Define the ETFs you want to analyze
etfs = ['SPY', 'QQQ', 'IWM']
# Download the historical data for each ETF (must come first)

historical_data = yf.download(etfs, start='2004-01-01', end='2024-02-28', auto_adjust=False)
adj_close = historical_data.xs('Adj Close', axis=1, level=0)
returns = adj_close.pct_change().dropna()


# Calculate the correlation matrix
correlation = returns.corr()

# Calculate the covariance matrix
covariance = returns.cov()

# Calculate the tracking error
tracking_error = (returns - returns['SPY']).abs().mean()

# Calculate the Sharpe ratio
sharpe_ratio = returns.mean() / returns.std()


# Calculate the annualized volatility

annualized_volatility = returns.std() * np.sqrt(252)

# Calculate the volatility spread
volatility_spread = (returns.std() - returns['SPY'].std()).abs()

# Save the metrics in a DataFrame
table = pd.DataFrame({
    'ETF': etfs,
    'Correlation': correlation.loc['SPY', etfs],
    'Covariance': covariance.loc['SPY', etfs],
    'Tracking Error': tracking_error[etfs],
    'Sharpe Ratio': sharpe_ratio[etfs],
    'Annualized Volatility': annualized_volatility[etfs],
    'Volatility Spread': volatility_spread[etfs],
})

print(table)


# Calculate the returns of each asset
returns = data.pct_change()

# Calculate the correlation matrix
correlation_matrix = returns.corr()


def color_correlation(val):
    """
    Takes a scalar and returns a string with
    the css property `'color: red'` for values
    close to -1, `'color: green'` for values
    close to 1, and black otherwise.
    """
    color = 'black'
    if np.isclose(val, -1):
        color = 'red'
    elif np.isclose(val, 1):
        color = 'green'
    return 'color: %s' % color


styled_correlation_matrix = correlation_matrix.style.map(color_correlation)

print(correlation_matrix)
