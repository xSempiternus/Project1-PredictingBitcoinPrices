"""Reparte un aporte mensual y deja que el modelo decida la parte de Bitcoin.

Los porcentajes base son un criterio fijo, no salen del modelo. El modelo de
Bagging (``backtest.py``) sólo conoce BTC-USD: si su señal es estar comprado, se
compra Bitcoin; si es quedarse fuera, esa parte va al destino estable.

Uso::

    python src/aporte.py 100000             # etapa 1: aún sin fondo de emergencia
    python src/aporte.py 100000 --etapa 2   # con el fondo de emergencia ya completo
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

import actualizar
import backtest

BITCOIN = "Bitcoin"
# El primer destino de cada etapa es el estable: recibe lo que no va a Bitcoin y el redondeo.
ETAPAS = {
    1: {"Fondo de emergencia": 60, "Fondo global de acciones": 30, "Acciones individuales": 7, BITCOIN: 3},
    2: {"Renta fija": 40, "Fondo global de acciones": 45, "Acciones individuales": 10, BITCOIN: 5},
}


def repartir(monto: int, comprar_btc: bool, etapa: int = 1) -> dict[str, int]:
    """Pesos enteros por destino; siempre suman ``monto``."""
    if monto <= 0:
        raise ValueError("El monto debe ser mayor que cero.")
    pesos = ETAPAS[etapa]
    estable = next(iter(pesos))
    reparto = {destino: monto * p // 100 for destino, p in pesos.items()}
    if not comprar_btc:
        reparto[BITCOIN] = 0
    reparto[estable] += monto - sum(reparto.values())
    return reparto


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("monto", type=int, help="pesos a repartir, sin puntos")
    parser.add_argument("--etapa", type=int, choices=ETAPAS, default=1)
    args = parser.parse_args()
    if args.monto <= 0:
        parser.error("el monto debe ser mayor que cero")

    actualizar.actualizar()
    senal = backtest.senal_manana(backtest.cargar_precios())
    print(backtest.texto_senal(senal) + "\n")
    if senal.fecha < datetime.now(timezone.utc).date():
        print("AVISO: la fuente aún no publica el último cierre; esta señal está atrasada.\n")
    for destino, pesos in repartir(args.monto, senal.comprado, args.etapa).items():
        print(f"{destino:<26} ${pesos:>12,}  {pesos / args.monto:6.1%}".replace(",", "."))


if __name__ == "__main__":
    main()
