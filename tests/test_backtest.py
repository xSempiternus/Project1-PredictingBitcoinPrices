"""Pruebas del backtest. No necesitan scikit-learn: usan modelos de juguete."""

import numpy as np
import pandas as pd
import pytest

import backtest as bt
from simulator import sharpe_por_operacion, trade_log


class Promedio:
    """Modelo de juguete: predice el promedio de lo que vio al entrenar."""

    def fit(self, x, y):
        self.media = float(np.mean(y))
        return self

    def predict(self, x):
        return np.full(len(x), self.media)


class PrimerRezago:
    """Modelo de juguete: predice el primer rezago (momentum de un día)."""

    def fit(self, x, y):
        return self

    def predict(self, x):
        return x[:, 0]


def cierres_sinteticos(n=260, semilla=1):
    rng = np.random.default_rng(semilla)
    c = 100 * np.cumprod(1 + rng.normal(0.001, 0.03, n))
    return pd.Series(c, index=pd.date_range("2022-01-01", periods=n, freq="D"), name="Close")


def test_matriz_rezagos_desplaza_cada_columna():
    r = np.arange(1.0, 8.0)
    x = bt.matriz_rezagos(r, rezagos=3)
    assert x[4].tolist() == [4.0, 3.0, 2.0]  # r[3], r[2], r[1]
    assert x[1].tolist() == [1.0, 0.0, 0.0]


def test_walk_forward_no_mira_el_futuro():
    rng = np.random.default_rng(0)
    y = rng.normal(size=220)
    d = 180
    base = bt.walk_forward(bt.matriz_rezagos(y), y, Promedio)
    y2 = y.copy()
    y2[d] += 50.0  # cambia el retorno que se está prediciendo
    otra = bt.walk_forward(bt.matriz_rezagos(y2), y2, Promedio)
    np.testing.assert_array_equal(base[: d + 1], otra[: d + 1])
    assert np.isnan(base[: bt.VENTANA]).all()
    assert not np.isnan(base[bt.VENTANA :]).any()


def test_el_notebook_veia_el_retorno_de_la_operacion():
    cierres = bt.cargar_precios()
    x = bt.matriz_rezagos(bt.retornos_modelo(cierres))
    visto = bt.rezago_del_notebook(x)
    c = cierres.to_numpy()
    operado = np.array(
        [(c[i + bt.VENTANA + 1] / c[i + bt.VENTANA] - 1) * 100 for i in range(len(visto))]
    )
    assert np.corrcoef(visto, operado)[0, 1] > 0.99


def test_posiciones_con_histeresis():
    pred = np.array([0.1, 0.6, 0.0, -0.2, -0.7, 0.3, 0.9])
    assert bt.posiciones(pred, umbral=0.5).tolist() == [0, 1, 1, 1, 0, 0, 1]


def test_costos_en_cada_compra_y_venta():
    pos = np.array([1.0, 1.0, 0.0, 0.0])
    r = np.array([0.02, 0.01, 0.05, -0.03])
    ret = bt.retornos_estrategia(pos, r, costo=0.001)
    np.testing.assert_allclose(ret, [0.019, 0.01, -0.001, 0.0])


def test_sharpe_y_caida_maxima():
    ret = np.array([0.01, -0.02, 0.03, 0.0])
    esperado = ret.mean() / ret.std(ddof=1) * np.sqrt(365)
    assert bt.sharpe_anual(ret) == pytest.approx(esperado)
    assert bt.caida_maxima(np.array([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
    assert np.isnan(bt.sharpe_anual(np.zeros(5)))


def test_intervalo_del_sharpe_contiene_la_estimacion_y_es_reproducible():
    ret = np.random.default_rng(3).normal(0.002, 0.02, 250)
    lo, hi = bt.ic_sharpe(ret, n=2000)
    assert lo < bt.sharpe_anual(ret) < hi
    assert (lo, hi) == bt.ic_sharpe(ret, n=2000)


def test_permutacion_distingue_acierto_de_azar():
    r = np.random.default_rng(4).normal(0, 0.03, 250)
    clarividente = r * 100  # sabe el retorno de antemano
    ruido = np.random.default_rng(5).normal(0, 2, 250)
    assert bt.prueba_permutacion(clarividente, r, n=300) < 0.01
    assert bt.prueba_permutacion(ruido, r, n=300) > 0.05


def test_trade_log_reproduce_el_simulador_del_notebook():
    data = pd.DataFrame({"Close": [100.0, 100, 100, 110, 121, 100, 90]})
    preds = np.array([1.0, 0.0, 0.0, -1.0, 0.0])  # compra a 100, vende a 121
    log = trade_log(data, preds, buy_threshold=0.5, stake=100)
    assert log["buy_points"] == [0] and log["sell_points"] == [3]
    assert log["balances"][-1] == pytest.approx(21.0)
    assert sharpe_por_operacion([0, 10, 10, 5, 20]) == pytest.approx(
        np.mean([0.1, -0.05, 0.15]) / np.std([0.1, -0.05, 0.15])
    )


def test_correr_entrega_las_cuatro_estrategias():
    informe = bt.correr(cierres_sinteticos(), crear_modelo=PrimerRezago, permutar=False)
    nombres = [r.nombre for r in informe["resultados"]]
    assert nombres[0].startswith("Modelo") and nombres[-1] == "Comprar y mantener"
    assert informe["dias"] == 259 - bt.VENTANA
    tabla = bt.tabla_markdown(informe)
    assert tabla.count("\n| ") == 5  # encabezado + 4 filas
    # el modelo de juguete "primer rezago" es el ingenuo: mismas posiciones
    modelo, _, ingenuo, _ = informe["resultados"]
    np.testing.assert_allclose(modelo.ret, ingenuo.ret)


def test_desde_evalua_solo_esos_dias_con_las_mismas_predicciones():
    cierres = cierres_sinteticos(n=300)
    completo = bt.correr(cierres, crear_modelo=Promedio, permutar=False)
    desde = cierres.index[220]
    parcial = bt.correr(cierres, crear_modelo=Promedio, permutar=False, desde=str(desde.date()))
    assert parcial["desde"] == desde.date()
    assert parcial["dias"] == 300 - 220
    # comprar y mantener en el tramo: mismos retornos diarios que el tramo del completo
    np.testing.assert_allclose(parcial["resultados"][-1].ret[1:], completo["resultados"][-1].ret[-79:])


def test_hasta_ignora_los_datos_posteriores():
    cierres = cierres_sinteticos(n=300)
    corto = bt.correr(cierres, crear_modelo=Promedio, permutar=False, hasta=str(cierres.index[249].date()))
    igual = bt.correr(cierres.iloc[:250], crear_modelo=Promedio, permutar=False)
    assert corto["hasta"] == cierres.index[249].date()
    np.testing.assert_allclose(corto["resultados"][0].ret, igual["resultados"][0].ret)


def test_prediccion_de_manana_es_la_del_walk_forward():
    cierres = cierres_sinteticos(n=200)
    y = bt.retornos_modelo(cierres)
    pred = bt.walk_forward(bt.matriz_rezagos(y), y, Promedio)
    for k in (bt.VENTANA, 170, len(y) - 1):
        # con los cierres 0…k se predice el retorno k (del cierre k al k+1)
        assert bt.predecir_siguiente(cierres.iloc[: k + 1], Promedio) == pytest.approx(pred[k])


def test_senal_cruza_el_umbral_o_mantiene_la_ultima():
    cierres = cierres_sinteticos(n=200)
    # momentum de un día: la señal depende de los últimos retornos
    c = cierres.copy()
    c.iloc[-1] = c.iloc[-2] * 1.02  # hoy subió 2 %: el primer rezago supera el umbral
    s = bt.senal_manana(c, PrimerRezago)
    assert s.comprado and s.cambia and s.fecha == (c.index[-1] + pd.Timedelta(days=1)).date()

    c.iloc[-2] = c.iloc[-3] * 0.97  # ayer bajó 3 %: señal de venta
    c.iloc[-1] = c.iloc[-2] * 1.001  # hoy casi plano: no cruza, manda la señal de ayer
    s = bt.senal_manana(c, PrimerRezago)
    assert not s.comprado and not s.cambia and s.desde_cuando == c.index[-1].date()
    assert "QUEDARSE FUERA" in bt.texto_senal(s)
