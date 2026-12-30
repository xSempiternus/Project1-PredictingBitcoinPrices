"""Pruebas de la actualización de datos. No usan internet: la descarga es falsa."""

from datetime import date, datetime, timezone

import pandas as pd
import pytest

import actualizar as act


def _ts(dia):
    return int(datetime.fromisoformat(dia).replace(tzinfo=timezone.utc).timestamp())


def respuesta_yahoo(dias, cierres, ajustado=True):
    """Imita la respuesta del endpoint de gráficos de Yahoo."""
    n = len(dias)
    indicadores = {
        "quote": [
            {
                "open": [c - 1 if c is not None else None for c in cierres],
                "high": [c + 2 if c is not None else None for c in cierres],
                "low": [c - 2 if c is not None else None for c in cierres],
                "close": list(cierres),
                "volume": [1000 + i for i in range(n)],
            }
        ]
    }
    if ajustado:
        indicadores["adjclose"] = [{"adjclose": list(cierres)}]
    return {"chart": {"result": [{"timestamp": [_ts(d) for d in dias], "indicators": indicadores}]}}


def csv_inicial(tmp_path):
    ruta = tmp_path / "BTC-USD.csv"
    ruta.write_text(
        "Date,Open,High,Low,Close,Adj Close,Volume\n"
        "2023-07-01,30471.847656,30641.289063,30328.865234,30590.078125,30590.078125,9086606733\n"
        "2023-07-02,30587.269531,30766.140625,30264.019531,30620.769531,30620.769531,10533418042\n"
    )
    return ruta


def test_filas_desde_yahoo_usa_dias_utc_y_descarta_duplicados_y_vacios():
    r = respuesta_yahoo(["2023-07-03", "2023-07-04", "2023-07-05", "2023-07-05"], [10.0, None, 12.0, 13.0])
    filas = act.filas_desde_yahoo(r)
    assert filas.columns.tolist() == act.COLUMNAS
    assert filas["Date"].tolist() == ["2023-07-03", "2023-07-05"]
    assert filas["Close"].tolist() == [10.0, 13.0]  # la última vela del día manda
    assert filas["Volume"].dtype == "int64"


def test_filas_desde_yahoo_sin_adjclose_usa_el_cierre():
    filas = act.filas_desde_yahoo(respuesta_yahoo(["2023-07-03"], [10.0], ajustado=False))
    assert filas["Adj Close"].tolist() == [10.0]


def test_actualizar_solo_agrega_y_no_toca_lo_que_habia(tmp_path):
    ruta = csv_inicial(tmp_path)
    antes = ruta.read_text().splitlines()
    pedidos = []

    def descarga_falsa(desde, hasta):
        pedidos.append((desde, hasta))
        # Yahoo puede devolver de más: un día repetido y la vela de hoy sin cerrar
        dias = ["2023-07-02", "2023-07-03", "2023-07-04", "2023-07-05"]
        return respuesta_yahoo(dias, [99.0, 31000.5, 31100.25, 31200.0])

    agregadas = act.actualizar(ruta, hasta=date(2023, 7, 4), descargar=descarga_falsa)
    despues = ruta.read_text().splitlines()
    assert pedidos == [(date(2023, 7, 3), date(2023, 7, 4))]
    assert agregadas == 2
    assert despues[: len(antes)] == antes  # mismas filas, mismo formato
    assert [f.split(",")[0] for f in despues[len(antes) :]] == ["2023-07-03", "2023-07-04"]
    assert despues[-1].split(",")[4] == "31100.250000"


def test_actualizar_al_dia_no_descarga(tmp_path):
    ruta = csv_inicial(tmp_path)

    def no_deberia_llamarse(desde, hasta):
        raise AssertionError("no hacía falta descargar")

    assert act.actualizar(ruta, hasta=date(2023, 7, 2), descargar=no_deberia_llamarse) == 0


def test_actualizar_con_un_dia_faltante_no_guarda_nada(tmp_path):
    ruta = csv_inicial(tmp_path)
    antes = ruta.read_text()
    with pytest.raises(ValueError, match="Faltan 1 días"):
        act.actualizar(
            ruta,
            hasta=date(2023, 7, 5),
            descargar=lambda d, h: respuesta_yahoo(["2023-07-03", "2023-07-05"], [1.0, 2.0]),
        )
    assert ruta.read_text() == antes


def test_el_csv_del_repo_no_tiene_huecos():
    datos = pd.read_csv(act.RUTA_DATOS)
    assert act.dias_faltantes(datos["Date"]) == []
    assert datos["Date"].is_monotonic_increasing
