"""Simulador de operaciones del notebook ``Bagging_modeling.ipynb``.

``trade_log`` hace el cálculo (operaciones y saldo) sin graficar, para poder
reproducir las cifras del notebook desde ``src/backtest.py`` y desde los tests.
``simulate`` mantiene el comportamiento original: grafica e imprime MSE y Sharpe.
"""

import numpy as np
import pandas as pd


def trade_log(data, preds, buy_threshold=0.5, stake=100):
    """Recorre las predicciones y simula compras y ventas como el notebook.

    Compra al cierre del día cuando la predicción supera ``buy_threshold`` (en %)
    y no hay posición; vende cuando baja de ``-buy_threshold``.

    Devuelve un dict con ``true``, ``pred``, ``balances``, ``buy_points`` y
    ``sell_points``.
    """
    close = data.Close.to_numpy()
    true, pred, balances = [], [], []

    buy_price = 0
    buy_points, sell_points = [], []
    balance = 0

    start_index = len(data) - len(preds) - 1
    for i in range(len(preds)):
        last_close = close[i + start_index - 1]
        current_close = close[i + start_index]

        true.append(current_close)
        pred.append(last_close * (1 + preds[i] / 100))

        if preds[i] > buy_threshold and buy_price == 0:
            buy_price = true[-1]
            buy_points.append(i)

        elif preds[i] < -buy_threshold and not buy_price == 0:
            profit = (current_close - buy_price) * stake / buy_price
            balance += profit
            buy_price = 0
            sell_points.append(i)

        balances.append(balance)

    return {
        "true": np.array(true),
        "pred": np.array(pred),
        "balances": np.array(balances),
        "buy_points": buy_points,
        "sell_points": sell_points,
    }


def sharpe_por_operacion(balances, stake=100):
    """Sharpe tal como lo calcula el notebook: media/desviación de la ganancia
    de cada operación cerrada, sin anualizar ni descontar costos."""
    pct_returns = pd.Series(balances).diff() / stake
    pct_returns = pct_returns[pct_returns != 0].dropna()
    return float(np.mean(pct_returns) / np.std(pct_returns))


def simulate(data, preds):
    import matplotlib.pyplot as plt

    stake = 100
    log = trade_log(data, preds, buy_threshold=0.5, stake=stake)
    true, pred = log["true"], log["pred"]
    buy_points, sell_points = log["buy_points"], log["sell_points"]

    plt.figure()

    plt.subplot(2, 1, 1)
    plt.plot(true, label='True')
    plt.plot(pred, label='pred')
    plt.scatter(buy_points, true[buy_points]+500, marker='v',
                c='blue', s=5, zorder=10)
    plt.scatter(sell_points, true[sell_points]-500, marker='^'
                , c='red', s=5, zorder=10)
    plt.title('Trades')

    plt.subplot(2, 1, 2)
    plt.plot(log["balances"])
    plt.title('Profit')
    print('MSE: %.2f' % np.mean((true - pred) ** 2))
    print('Sharpe: %.2f' % sharpe_por_operacion(log["balances"], stake))
