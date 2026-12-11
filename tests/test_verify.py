import sys

import pytest
from PIL import Image

import verify
from verify import verificar_imagen


def test_falla_sin_pesos_entrenados(tmp_path):
    imagen = tmp_path / "muestra.jpg"
    Image.new("RGB", (32, 32), (100, 100, 100)).save(imagen)

    with pytest.raises(RuntimeError):
        verificar_imagen(str(imagen), str(tmp_path / "no_existe.pth"))


def test_main_devuelve_codigo_1_si_falla(monkeypatch, capsys):
    def fallar(*args, **kwargs):
        raise RuntimeError("fallo simulado")

    monkeypatch.setattr(verify, "verificar_lote", fallar)
    monkeypatch.setattr(sys, "argv", ["verify.py", "ruta_inexistente"])

    assert verify.main() == 1
    assert "Error al procesar la ruta" in capsys.readouterr().out


def test_main_devuelve_codigo_0_si_termina(monkeypatch, capsys):
    monkeypatch.setattr(verify, "verificar_lote", lambda *args, **kwargs: [])
    monkeypatch.setattr(sys, "argv", ["verify.py", "ruta", "--json"])

    assert verify.main() == 0
    assert '"total": 0' in capsys.readouterr().out
