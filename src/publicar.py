"""Actualiza los cierres y escribe la señal del día en JSON para la app web (``web/``)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import actualizar
import aporte
import backtest

RUTA_SENAL = Path(__file__).resolve().parent.parent / "web" / "senal.json"


def contenido(senal: backtest.Senal) -> dict[str, object]:
    return {
        "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fecha": senal.fecha.isoformat(),
        "comprar": bool(senal.comprado),
        "prediccion": round(senal.prediccion, 2),
        "ultimo_cierre": round(senal.ultimo_cierre, 2),
        "etapas": {str(e): [[d, p] for d, p in pesos.items()] for e, pesos in aporte.ETAPAS.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=RUTA_SENAL)
    args = parser.parse_args()
    actualizar.actualizar()
    datos = contenido(backtest.senal_manana(backtest.cargar_precios()))
    args.salida.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(datos, ensure_ascii=False))


if __name__ == "__main__":
    main()
