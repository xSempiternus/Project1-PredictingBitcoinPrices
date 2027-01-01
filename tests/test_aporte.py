import pytest

import aporte


def test_senal_de_compra_usa_los_porcentajes_base():
    assert list(aporte.repartir(100_000, True).values()) == [60_000, 30_000, 7_000, 3_000]


def test_fuera_manda_bitcoin_al_fondo_de_emergencia():
    assert list(aporte.repartir(100_000, False).values()) == [63_000, 30_000, 7_000, 0]


@pytest.mark.parametrize("etapa", [1, 2])
@pytest.mark.parametrize("monto", [1, 99, 100_001])
@pytest.mark.parametrize("comprar", [True, False])
def test_siempre_suma_el_monto(monto, comprar, etapa):
    r = aporte.repartir(monto, comprar, etapa)
    assert sum(r.values()) == monto and min(r.values()) >= 0


def test_porcentajes_suman_cien():
    assert all(sum(p.values()) == 100 for p in aporte.ETAPAS.values())


def test_rechaza_monto_invalido():
    with pytest.raises(ValueError):
        aporte.repartir(0, True)
