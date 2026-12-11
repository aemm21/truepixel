import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from checkpoint import guardar_checkpoint
from evaluate_ood import _listar_generadores, evaluar_ood, main
from model import TruePixelNet


def _crear_imagen(ruta, color=(120, 80, 40)):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(ruta)


def _preparar_ood(tmp_path):
    reales = tmp_path / "reales"
    ood = tmp_path / "ood"
    _crear_imagen(reales / "real.jpg")
    _crear_imagen(ood / "ai_sd15" / "a.jpg", (10, 20, 30))
    _crear_imagen(ood / "ai_flux" / "b.jpg", (40, 50, 60))
    _crear_imagen(ood / "no_es_generador" / "ignorar.jpg")

    modelo = tmp_path / "modelo.pth"
    guardar_checkpoint(TruePixelNet(pretrained=False), modelo)
    return reales, ood, modelo


def test_listar_generadores_solo_ai(tmp_path):
    _, ood, _ = _preparar_ood(tmp_path)

    generadores = _listar_generadores(str(ood))

    assert [ruta.name for ruta in generadores] == ["ai_flux", "ai_sd15"]


def test_evaluar_ood_genera_resumen_por_generador(tmp_path):
    reales, ood, modelo = _preparar_ood(tmp_path)
    salida = tmp_path / "salida"

    resultado = evaluar_ood(
        str(reales),
        str(ood),
        str(modelo),
        salida=str(salida),
        batch_size=2,
        num_workers=0,
        device=torch.device("cpu"),
        progreso=False,
    )

    assert len(resultado["generadores"]) == 2
    assert not resultado["errores"]
    assert {fila["generador"] for fila in resultado["generadores"]} == {"ai_flux", "ai_sd15"}
    assert (salida / "resumen_ood.csv").is_file()
    assert (salida / "resumen_ood.json").is_file()
    assert (salida / "ai_sd15.json").is_file()
    assert (salida / "ai_sd15.csv").is_file()

    resumen = json.loads((salida / "resumen_ood.json").read_text(encoding="utf-8"))
    assert len(resumen["generadores"]) == 2
    assert all(fila["total"] == 2 for fila in resumen["generadores"])


def test_evaluar_ood_sin_generadores_falla(tmp_path):
    reales = tmp_path / "reales"
    ood = tmp_path / "ood"
    _crear_imagen(reales / "real.jpg")
    ood.mkdir()
    modelo = tmp_path / "modelo.pth"
    guardar_checkpoint(TruePixelNet(pretrained=False), modelo)

    with pytest.raises(ValueError, match="ai_\\*"):
        evaluar_ood(
            str(reales),
            str(ood),
            str(modelo),
            salida=str(tmp_path / "salida"),
            num_workers=0,
            device=torch.device("cpu"),
            progreso=False,
        )


def test_main_devuelve_codigo_1_si_falla(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate_ood.py",
            "--dir_reales", str(tmp_path / "no_existe"),
            "--dir_ood", str(tmp_path),
        ],
    )

    assert main() == 1
    assert "No se pudo evaluar OOD" in capsys.readouterr().err


def test_evaluar_ood_omite_generador_invalido(tmp_path):
    reales, ood, modelo = _preparar_ood(tmp_path)
    (ood / "ai_vacio").mkdir()

    resultado = evaluar_ood(
        str(reales),
        str(ood),
        str(modelo),
        salida=str(tmp_path / "salida"),
        batch_size=2,
        num_workers=0,
        device=torch.device("cpu"),
        progreso=False,
    )

    assert len(resultado["generadores"]) == 2
    assert [error["generador"] for error in resultado["errores"]] == ["ai_vacio"]
