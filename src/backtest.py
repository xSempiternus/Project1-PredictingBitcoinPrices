"""Backtest del modelo de Bagging: ¿le gana al mercado?

El notebook ``Bagging_modeling.ipynb`` reporta un Sharpe de 1,18 calculado por
operación, sin costos y sin nada contra qué comparar. Este script repite el
walk-forward con una alineación sin mirar el futuro y mide la estrategia contra
dos referencias, con costos y con incertidumbre:

* **Comprar y mantener** BTC en los mismos días.
* **Modelo ingenuo**: predice que mañana el retorno será igual al de hoy y opera
  con la misma regla de umbral que el modelo.

Métricas: retorno total, Sharpe anualizado (365 días, el mercado no cierra) con
intervalo de confianza del 95 % por bootstrap de bloques, caída máxima, número de
operaciones y una prueba de permutación (¿el modelo elige mejor los días que el
azar con la misma cantidad de señales?).

Alineación. En el día ``d`` se decide al cierre del día ``d-1``: las variables son
los retornos hasta ``d-1``, el modelo se entrena con los 150 días previos cuyos
retornos ya se conocen, y la posición gana o pierde el retorno de ``d-1`` a ``d``.
El notebook, en cambio, al comprar al cierre de un día usaba como primer rezago el
retorno del día siguiente (ver ``rezago_del_notebook``).

Uso::

    python src/backtest.py                 # tabla en Markdown y señal de mañana
    python src/backtest.py --grafico reports/backtest.png
    python src/backtest.py --desde 2023-07-04   # sólo días que el modelo nunca vio
    python src/backtest.py --hasta 2023-07-03   # el período original del notebook
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RUTA_DATOS = Path(__file__).resolve().parent.parent / "data" / "raw_data" / "BTC-USD.csv"
DIAS_POR_ANO = 365
VENTANA = 150
REZAGOS = 20
UMBRAL = 0.5
"""Umbral de la señal, en % de retorno predicho (el mismo del notebook)."""
COSTO = 0.001
"""Costo por operación: 0,1 % del monto en cada compra y en cada venta."""
SEMILLA = 2059033


# --------------------------------------------------------------------- datos


def cargar_precios(ruta: str | Path = RUTA_DATOS) -> pd.Series:
    """Cierres diarios indexados por fecha."""
    datos = pd.read_csv(ruta).dropna()
    datos["Date"] = pd.to_datetime(datos["Date"])
    return datos.set_index("Date")["Close"].sort_index()


def retornos_modelo(cierres: pd.Series) -> np.ndarray:
    """Variable que usa el modelo, igual que el notebook: diferencia dividida por
    el cierre del día (no el anterior), en %, redondeada a 8 decimales.

    El elemento ``k`` es el movimiento del cierre ``k`` al ``k+1``."""
    c = cierres.to_numpy(dtype=float)
    return np.around(np.diff(c) / c[1:] * 100, decimals=8)


def retornos_reales(cierres: pd.Series) -> np.ndarray:
    """Retorno simple de un día, el que gana una posición comprada: ``c[k+1]/c[k]-1``."""
    c = cierres.to_numpy(dtype=float)
    return c[1:] / c[:-1] - 1


def matriz_rezagos(r: np.ndarray, rezagos: int = REZAGOS) -> np.ndarray:
    """Fila ``j``: ``r[j-1], r[j-2], …, r[j-rezagos]`` (ceros antes del inicio)."""
    x = np.zeros((len(r), rezagos))
    for k in range(1, rezagos + 1):
        x[k:, k - 1] = r[:-k]
    return x


# ------------------------------------------------------------------- modelo


def crear_bagging(semilla: int = SEMILLA):
    """El modelo del notebook: 28 árboles de profundidad 2."""
    from sklearn.ensemble import BaggingRegressor
    from sklearn.tree import DecisionTreeRegressor

    return BaggingRegressor(
        n_estimators=28, estimator=DecisionTreeRegressor(max_depth=2), random_state=semilla
    )


def walk_forward(
    x: np.ndarray,
    y: np.ndarray,
    crear_modelo: Callable[[], object],
    ventana: int = VENTANA,
    inicio: int = 0,
) -> np.ndarray:
    """Predicción de ``y[d]`` para cada ``d >= max(ventana, inicio)`` entrenando sólo
    con las filas ``d-ventana … d-1``. Devuelve ``NaN`` donde no hay predicción."""
    pred = np.full(len(y), np.nan)
    for d in range(max(ventana, inicio), len(y)):
        modelo = crear_modelo()
        modelo.fit(x[d - ventana : d], y[d - ventana : d])
        pred[d] = float(modelo.predict(x[d : d + 1])[0])
    return pred


def rezago_del_notebook(x: np.ndarray, ventana: int = VENTANA) -> np.ndarray:
    """Primer rezago que veía el notebook en cada operación.

    El notebook predecía con la fila ``i+ventana+1`` y el simulador operaba al
    cierre ``i+ventana``; esa fila trae como primer rezago el retorno del cierre
    ``i+ventana`` al ``i+ventana+1``, es decir, el de la propia operación."""
    n = len(x) - ventana - 1
    return np.array([x[i + ventana + 1, 0] for i in range(n)])


def predecir_siguiente(
    cierres: pd.Series, crear_modelo: Callable[[], object] = crear_bagging, ventana: int = VENTANA
) -> float:
    """Retorno predicho (en %) del último cierre al siguiente, con la misma receta
    del walk-forward: entrena con los ``ventana`` días previos cuyo retorno ya se conoce."""
    y = retornos_modelo(cierres)
    x = matriz_rezagos(np.append(y, 0.0))  # la última fila trae los rezagos de mañana
    modelo = crear_modelo()
    modelo.fit(x[len(y) - ventana : len(y)], y[-ventana:])
    return float(modelo.predict(x[len(y) :])[0])


# ---------------------------------------------------------------- estrategia


def posiciones(pred: np.ndarray, umbral: float = UMBRAL) -> np.ndarray:
    """Regla del notebook: entra si la predicción supera ``umbral``, sale si baja
    de ``-umbral``, y si no mantiene lo que tenía. 1 = comprado, 0 = fuera."""
    pos = np.zeros(len(pred))
    actual = 0.0
    for d, p in enumerate(pred):
        if p > umbral:
            actual = 1.0
        elif p < -umbral:
            actual = 0.0
        pos[d] = actual
    return pos


def retornos_estrategia(pos: np.ndarray, r: np.ndarray, costo: float = COSTO) -> np.ndarray:
    """Retorno diario neto: posición por retorno menos el costo de cada cambio.
    Se parte sin posición, así que la primera compra también paga."""
    cambios = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return pos * r - costo * cambios


# ------------------------------------------------------------------ métricas


def sharpe_anual(ret: np.ndarray) -> float:
    sd = np.std(ret, ddof=1)
    if sd == 0:
        return float("nan")
    return float(np.mean(ret) / sd * np.sqrt(DIAS_POR_ANO))


def caida_maxima(ret: np.ndarray) -> float:
    valor = np.cumprod(1 + ret)
    return float(np.min(valor / np.maximum.accumulate(valor)) - 1)


def ic_sharpe(
    ret: np.ndarray, bloque: int = 10, n: int = 5000, semilla: int = SEMILLA, nivel: float = 0.95
) -> tuple[float, float]:
    """Intervalo de confianza del Sharpe anualizado por bootstrap de bloques móviles.

    Se remuestrea por bloques de ``bloque`` días contiguos para conservar la
    autocorrelación de corto plazo de los retornos."""
    rng = np.random.default_rng(semilla)
    largo = len(ret)
    n_bloques = int(np.ceil(largo / bloque))
    inicios = rng.integers(0, largo - bloque + 1, size=(n, n_bloques))
    indices = (inicios[:, :, None] + np.arange(bloque)).reshape(n, -1)[:, :largo]
    muestras = ret[indices]
    sd = muestras.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpes = muestras.mean(axis=1) / sd * np.sqrt(DIAS_POR_ANO)
    sharpes = sharpes[np.isfinite(sharpes)]
    cola = (1 - nivel) / 2
    return float(np.quantile(sharpes, cola)), float(np.quantile(sharpes, 1 - cola))


def prueba_permutacion(
    pred: np.ndarray,
    r: np.ndarray,
    costo: float = COSTO,
    umbral: float = UMBRAL,
    n: int = 2000,
    semilla: int = SEMILLA,
) -> float:
    """Valor p de una cola: fracción de órdenes al azar de las mismas predicciones
    cuyo Sharpe neto iguala o supera al real. Mide si el modelo acierta *cuándo*
    estar comprado, más allá de cuántas veces lo está."""
    rng = np.random.default_rng(semilla)
    observado = sharpe_anual(retornos_estrategia(posiciones(pred, umbral), r, costo))
    mejores = 0
    for _ in range(n):
        s = sharpe_anual(retornos_estrategia(posiciones(rng.permutation(pred), umbral), r, costo))
        if np.isfinite(s) and s >= observado:
            mejores += 1
    return (1 + mejores) / (1 + n)


@dataclass
class Resultado:
    nombre: str
    ret: np.ndarray
    operaciones: int
    dias_comprado: float
    permutacion_p: float | None = None

    @property
    def total(self) -> float:
        return float(np.prod(1 + self.ret) - 1)

    @property
    def sharpe(self) -> float:
        return sharpe_anual(self.ret)


def evaluar(nombre: str, pred: np.ndarray, r: np.ndarray, costo: float, permutar: bool) -> Resultado:
    pos = posiciones(pred)
    p = prueba_permutacion(pred, r, costo) if permutar else None
    return Resultado(
        nombre=nombre,
        ret=retornos_estrategia(pos, r, costo),
        operaciones=int(np.abs(np.diff(np.concatenate([[0.0], pos]))).sum()),
        dias_comprado=float(pos.mean()),
        permutacion_p=p,
    )


def comprar_y_mantener(r: np.ndarray, costo: float) -> Resultado:
    pos = np.ones(len(r))
    return Resultado("Comprar y mantener", retornos_estrategia(pos, r, costo), 1, 1.0)


# ------------------------------------------------------------------- informe


def correr(
    cierres: pd.Series,
    crear_modelo: Callable[[], object] = crear_bagging,
    costo: float = COSTO,
    permutar: bool = True,
    desde: str | None = None,
    hasta: str | None = None,
) -> dict[str, object]:
    """Backtest sobre los días con predicción, opcionalmente sólo de ``desde`` a
    ``hasta`` (fechas del cierre que gana o pierde la posición). Antes de ``desde``
    se usan los datos para entrenar, como en cualquier otro día."""
    if hasta is not None:
        cierres = cierres[: pd.Timestamp(hasta)]
    y = retornos_modelo(cierres)
    x = matriz_rezagos(y)
    r_real = retornos_reales(cierres)
    fechas = cierres.index[1:]  # fecha del cierre al que llega cada retorno
    inicio = 0 if desde is None else int(np.searchsorted(fechas, pd.Timestamp(desde)))
    pred = walk_forward(x, y, crear_modelo, inicio=inicio)
    dias = ~np.isnan(pred)
    if not dias.any():
        raise ValueError("no quedan días para evaluar en ese período")
    ingenuo = np.concatenate([[np.nan], y[:-1]])  # mañana igual que hoy

    r = r_real[dias]
    resultados = [
        evaluar("Modelo (Bagging)", pred[dias], r, costo, permutar),
        evaluar("Modelo (Bagging), sin costos", pred[dias], r, 0.0, False),
        evaluar("Ingenuo: mañana = hoy", ingenuo[dias], r, costo, permutar),
        comprar_y_mantener(r, costo),
    ]
    error = pred[dias] - y[dias]
    return {
        "desde": fechas[dias][0].date(),
        "hasta": fechas[dias][-1].date(),
        "dias": int(dias.sum()),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "acierto_direccion": float(np.mean(np.sign(pred[dias]) == np.sign(y[dias]))),
        "resultados": resultados,
        "fechas": fechas[dias],
    }


def _n(valor: float, formato: str) -> str:
    """Número con coma decimal."""
    return format(valor, formato).replace(".", ",")


def tabla_markdown(informe: dict[str, object]) -> str:
    filas = [
        f"Período evaluado: {informe['desde']} a {informe['hasta']} ({informe['dias']} días), "
        f"costo {_n(COSTO, '.1%')} por operación.",
        "",
        "| Estrategia | Retorno total | Sharpe anual | IC 95 % del Sharpe | Caída máxima "
        "| Operaciones | Días comprado | Permutación p |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for res in informe["resultados"]:  # type: ignore[union-attr]
        lo, hi = ic_sharpe(res.ret)
        p = "–" if res.permutacion_p is None else _n(res.permutacion_p, ".2f")
        filas.append(
            f"| {res.nombre} | {_n(res.total, '+.1%')} | {_n(res.sharpe, '.2f')} "
            f"| {_n(lo, '.2f')} a {_n(hi, '.2f')} | {_n(caida_maxima(res.ret), '.1%')} "
            f"| {res.operaciones} | {_n(res.dias_comprado, '.0%')} | {p} |"
        )
    filas += [
        "",
        f"Error del pronóstico (retorno en %): MAE {_n(informe['mae'], '.2f')}, "  # type: ignore[arg-type]
        f"RMSE {_n(informe['rmse'], '.2f')}, acierta la dirección "  # type: ignore[arg-type]
        f"{_n(informe['acierto_direccion'], '.0%')} de los días.",  # type: ignore[arg-type]
    ]
    return "\n".join(filas)


@dataclass
class Senal:
    fecha: object
    """Día que se opera: del cierre del último día de los datos al cierre de éste."""
    ultimo_cierre: float
    prediccion: float
    """Retorno predicho, en %."""
    comprado: bool
    """Posición que indica la regla con histéresis del backtest."""
    cambia: bool
    """``True`` si la predicción cruza el umbral (la señal es nueva)."""
    desde_cuando: object
    """Si no cruza, último día en que la predicción sí cruzó el umbral."""


def senal_manana(
    cierres: pd.Series,
    crear_modelo: Callable[[], object] = crear_bagging,
    umbral: float = UMBRAL,
    max_dias_atras: int = 365,
) -> Senal:
    """Señal para el día siguiente al último cierre, con la misma regla del backtest.

    Si la predicción no cruza ``±umbral`` la regla mantiene lo que tenía, así que se
    recorren los días anteriores (cada uno con su propio walk-forward) hasta el
    último que sí cruzó."""
    prediccion = predecir_siguiente(cierres, crear_modelo)
    fecha = (cierres.index[-1] + pd.Timedelta(days=1)).date()
    base = dict(fecha=fecha, ultimo_cierre=float(cierres.iloc[-1]), prediccion=prediccion)
    if abs(prediccion) > umbral:
        return Senal(**base, comprado=prediccion > umbral, cambia=True, desde_cuando=fecha)
    for atras in range(1, max_dias_atras + 1):
        previos = cierres.iloc[:-atras]
        if len(previos) <= VENTANA + 1:
            break
        p = predecir_siguiente(previos, crear_modelo)
        if abs(p) > umbral:
            dia = cierres.index[-atras].date()
            return Senal(**base, comprado=p > umbral, cambia=False, desde_cuando=dia)
    return Senal(**base, comprado=False, cambia=False, desde_cuando=None)


def texto_senal(s: Senal) -> str:
    accion = "COMPRAR (estar comprado)" if s.comprado else "QUEDARSE FUERA"
    if s.cambia:
        motivo = f"la predicción {'supera' if s.comprado else 'baja de'} {_n(UMBRAL if s.comprado else -UMBRAL, '+.1f')} %"
    elif s.desde_cuando is None:
        motivo = "ninguna predicción reciente cruzó el umbral"
    else:
        motivo = (
            f"la predicción no cruza ±{_n(UMBRAL, '.1f')} %, así que se mantiene la posición "
            f"de la última señal ({s.desde_cuando})"
        )
    return (
        f"Señal para el {s.fecha} (último cierre {format(s.ultimo_cierre, ',.0f').replace(',', '.')} USD): "
        f"{accion}. Retorno predicho {_n(s.prediccion, '+.2f')} %; {motivo}."
    )


def grafico(informe: dict[str, object], ruta: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=120)
    for res in informe["resultados"]:  # type: ignore[union-attr]
        if res.nombre.endswith("sin costos"):
            continue  # casi idéntica a la curva con costos; sólo ensucia
        ax.plot(informe["fechas"], np.cumprod(1 + res.ret), label=res.nombre, linewidth=1.6)
    ax.axhline(1, color="0.6", linewidth=0.8)
    ax.set_ylabel("Valor de 1 USD invertido")
    ax.set_title(f"Backtest walk-forward, costo {_n(COSTO, '.1%')} por operación")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datos", default=RUTA_DATOS, help="CSV de Yahoo Finance")
    parser.add_argument("--grafico", help="ruta del PNG con las curvas de valor")
    parser.add_argument("--desde", help="evaluar sólo desde esta fecha (AAAA-MM-DD)")
    parser.add_argument("--hasta", help="ignorar los datos posteriores a esta fecha (AAAA-MM-DD)")
    args = parser.parse_args()

    cierres = cargar_precios(args.datos)
    informe = correr(cierres, desde=args.desde, hasta=args.hasta)
    print(tabla_markdown(informe))
    if args.grafico:
        grafico(informe, args.grafico)
    if args.hasta is None:
        print()
        print(texto_senal(senal_manana(cierres)))


if __name__ == "__main__":
    main()
