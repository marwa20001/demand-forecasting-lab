# Rolling-origin backtest

Horizon 12 months, 24 forecast origins per series, one step apart. Each model is refitted at every origin using only data before it. Lower is better; MASE below 1 beats the seasonal naive forecast made in-sample.

## airline: International airline passengers, thousands, 1949-1960 (144 months)

| Model | MASE | MAPE % | MAE | RMSE | Fit time (s) |
|---|---|---|---|---|---|
| Lag regression (ridge) | 0.591 | 4.39 | 17.5 | 21.9 | 0.1 |
| Lag regression (gradient boosting) | 0.624 | 4.61 | 18.4 | 21.4 | 2.5 |
| Holt-Winters (multiplicative season) | 0.634 | 4.31 | 18.6 | 21.6 | 1.6 |
| Holt-Winters (additive season) | 0.685 | 4.63 | 20.1 | 23.3 | 1.8 |
| Seasonal naive (m=12) | 1.355 | 8.99 | 39.7 | 43.1 | 0.0 |
| Drift | 2.498 | 16.86 | 73.4 | 90.8 | 0.0 |
| Naive | 2.559 | 16.98 | 75.2 | 93.1 | 0.0 |

Best: **Lag regression (ridge)**. Empirical 80% interval (from the first 12 origins' errors) covered **65%** of actual values in the last 12 origins.

![airline forecast](airline_forecast.png)

## car_sales: Monthly car sales in Quebec, 1960-1968 (108 months)

| Model | MASE | MAPE % | MAE | RMSE | Fit time (s) |
|---|---|---|---|---|---|
| Holt-Winters (additive season) | 0.901 | 9.21 | 1422.3 | 1782.8 | 1.2 |
| Seasonal naive (m=12) | 0.945 | 8.68 | 1487.1 | 1757.6 | 0.0 |
| Holt-Winters (multiplicative season) | 1.047 | 10.13 | 1657.3 | 2041.3 | 1.4 |
| Lag regression (ridge) | 1.076 | 10.89 | 1703.4 | 2051.9 | 0.0 |
| Lag regression (gradient boosting) | 1.096 | 10.79 | 1733.6 | 2097.4 | 2.1 |
| Naive | 2.731 | 25.54 | 4306.6 | 5232.6 | 0.0 |
| Drift | 2.821 | 26.98 | 4450.2 | 5361.2 | 0.0 |

Best: **Holt-Winters (additive season)**. Empirical 80% interval (from the first 12 origins' errors) covered **69%** of actual values in the last 12 origins.

![car_sales forecast](car_sales_forecast.png)

