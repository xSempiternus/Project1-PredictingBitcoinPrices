"""Actualiza ``data/raw_data/BTC-USD.csv`` con los cierres diarios hasta ayer.

Baja las velas diarias de BTC-USD desde Yahoo Finance (la misma fuente del CSV
original), agrega sólo las fechas que faltan y deja intactas las filas que ya
estaban. Las fechas son días UTC, como en Yahoo: la vela de hoy todavía no cierra,
así que se descarta. Al terminar muestra la señal del modelo para el día siguiente
al último cierre.

Uso::

    python src/actualizar.py                 # baja lo que falta y muestra la señal
    python src/actualizar.py --sin-senal     # sólo los datos (no necesita scikit-learn)
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

RUTA_DATOS = Path(__file__).resolve().parent.parent / "data" / "raw_data" / "BTC-USD.csv"
COLUMNAS = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
URL_YAHOO = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    "?period1={desde}&period2={hasta}&interval=1d&events=history"
)


def ayer_utc() -> date:
    return datetime.now(timezone.utc).date() - timedelta(days=1)


def _segundos(dia: date) -> int:
    return int(datetime(dia.year, dia.month, dia.day, tzinfo=timezone.utc).timestamp())


def descargar_yahoo(desde: date, hasta: date, ticker: str = "BTC-USD") -> dict:
    """Respuesta JSON del endpoint de gráficos de Yahoo para ``desde … hasta`` (inclusive)."""
    url = URL_YAHOO.format(ticker=ticker, desde=_segundos(desde), hasta=_segundos(hasta + timedelta(days=1)))
    pedido = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(pedido, timeout=30) as respuesta:
        return json.load(respuesta)


def filas_desde_yahoo(respuesta: dict) -> pd.DataFrame:
    """Convierte la respuesta de Yahoo al formato del CSV, una fila por día UTC.

    Si Yahoo entrega dos velas para el mismo día (pasa con la vela en curso), se
    queda con la última. Descarta días sin cierre."""
    resultado = respuesta["chart"]["result"][0]
    cotizacion = resultado["indicators"]["quote"][0]
    ajustado = resultado["indicators"].get("adjclose", [{}])[0].get("adjclose", cotizacion["close"])
    filas = pd.DataFrame(
        {
            "Date": [datetime.fromtimestamp(t, timezone.utc).date().isoformat() for t in resultado["timestamp"]],
            "Open": cotizacion["open"],
            "High": cotizacion["high"],
            "Low": cotizacion["low"],
            "Close": cotizacion["close"],
            "Adj Close": ajustado,
            "Volume": cotizacion["volume"],
        }
    )
    filas = filas.dropna(subset=["Close"]).drop_duplicates("Date", keep="last")
    filas["Volume"] = filas["Volume"].fillna(0).astype("int64")
    return filas[COLUMNAS].reset_index(drop=True)


def fusionar(existentes: pd.DataFrame, nuevas: pd.DataFrame, hasta: date) -> pd.DataFrame:
    """Agrega a ``existentes`` las fechas de ``nuevas`` posteriores a su última fecha
    y hasta ``hasta`` inclusive. Nunca cambia una fila que ya estaba."""
    ultima = existentes["Date"].max()
    agregar = nuevas[(nuevas["Date"] > ultima) & (nuevas["Date"] <= hasta.isoformat())]
    return pd.concat([existentes, agregar], ignore_index=True)[COLUMNAS]


def dias_faltantes(fechas: pd.Series) -> list[str]:
    """Fechas que faltan entre la primera y la última (BTC cotiza todos los días)."""
    dias = pd.to_datetime(fechas)
    completo = pd.date_range(dias.min(), dias.max(), freq="D")
    return [d.date().isoformat() for d in completo.difference(dias)]


def actualizar(ruta: str | Path = RUTA_DATOS, hasta: date | None = None, descargar=descargar_yahoo) -> int:
    """Baja lo que falta hasta ``hasta`` (por omisión, ayer UTC) y reescribe el CSV.
    Devuelve cuántas filas agregó."""
    hasta = hasta or ayer_utc()
    existentes = pd.read_csv(ruta, dtype={"Date": str})
    desde = date.fromisoformat(existentes["Date"].max()) + timedelta(days=1)
    if desde > hasta:
        return 0
    nuevas = filas_desde_yahoo(descargar(desde, hasta))
    todo = fusionar(existentes, nuevas, hasta)
    huecos = dias_faltantes(todo["Date"])
    if huecos:
        raise ValueError(f"Faltan {len(huecos)} días en los datos, por ejemplo {huecos[:3]}; no se guardó nada.")
    todo.to_csv(ruta, index=False, float_format="%.6f")
    return len(todo) - len(existentes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datos", default=RUTA_DATOS, help="CSV a actualizar")
    parser.add_argument("--hasta", type=date.fromisoformat, help="última fecha a bajar (por omisión, ayer UTC)")
    parser.add_argument("--sin-senal", action="store_true", help="no calcular la señal de mañana")
    args = parser.parse_args()

    agregadas = actualizar(args.datos, args.hasta)
    datos = pd.read_csv(args.datos)
    print(f"{agregadas} días nuevos; {args.datos} llega al {datos['Date'].iloc[-1]} ({len(datos)} días).")
    if not args.sin_senal:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import backtest

        print(backtest.texto_senal(backtest.senal_manana(backtest.cargar_precios(args.datos))))


if __name__ == "__main__":
    main()
