"""Evaluación de un checkpoint de TruePixel sobre varios generadores OOD."""

import argparse
import csv
import json
import sys
from pathlib import Path

from config import RUTA_MODELO_POR_DEFECTO, __version__
from evaluate import _escribir_csv, _sanitizar_json, evaluar_modelo


def _listar_generadores(dir_ood):
    """Devuelve las subcarpetas ai_* ordenadas del directorio OOD."""
    raiz = Path(dir_ood)
    if not raiz.is_dir():
        raise FileNotFoundError(f"No se encontró la carpeta OOD: {dir_ood}")

    generadores = sorted(
        ruta for ruta in raiz.iterdir()
        if ruta.is_dir() and ruta.name.startswith("ai_")
    )
    if not generadores:
        raise ValueError(
            f"No hay subcarpetas 'ai_*' en '{dir_ood}'. "
            "Ejemplo: ai_sd15, ai_sdxl, ai_flux, ai_midjourney."
        )
    return generadores


def _fila_resumen(nombre, resumen):
    metricas = resumen["metricas"]
    mejor_f1 = resumen["mejor_f1"]
    mejor_balanceada = resumen["mejor_balanced_accuracy"]
    return {
        "generador": nombre,
        "total": resumen["total"],
        "reales": resumen["reales"],
        "sinteticas": resumen["sinteticas"],
        "accuracy": metricas["accuracy"],
        "auc": metricas["auc"],
        "f1": metricas["f1"],
        "precision": metricas["precision"],
        "recall": metricas["recall"],
        "especificidad": resumen["especificidad"],
        "mejor_f1_umbral": mejor_f1["umbral"],
        "mejor_f1": mejor_f1["f1"],
        "mejor_bal_umbral": mejor_balanceada["umbral"],
        "mejor_bal": mejor_balanceada["balanced_accuracy"],
    }


def _escribir_resumen(filas, ruta_csv, ruta_json):
    campos = list(filas[0])
    with open(ruta_csv, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(filas)

    ruta_json.write_text(
        json.dumps(
            _sanitizar_json({"version_api": __version__, "generadores": filas}),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def _imprimir_resumen(filas):
    print("=" * 96)
    print("🔎 RESUMEN OOD DE TruePixel")
    print("=" * 96)
    print(
        f"{'Generador':<18} {'N':>6} {'Acc':>7} {'AUC':>7} {'F1':>7} "
        f"{'Prec':>7} {'Recall':>7} {'Esp.':>7}"
    )
    print("-" * 96)
    for fila in filas:
        print(
            f"{fila['generador']:<18} {fila['total']:>6} "
            f"{fila['accuracy'] * 100:>6.2f}% {fila['auc']:>7.4f} "
            f"{fila['f1']:>7.4f} {fila['precision']:>7.4f} "
            f"{fila['recall']:>7.4f} {fila['especificidad']:>7.4f}"
        )
    print("=" * 96)


def evaluar_ood(
    dir_reales,
    dir_ood,
    ruta_modelo,
    salida="resultados_ood",
    batch_size=16,
    num_workers=2,
    umbral=0.5,
    recursivo=True,
    device=None,
    progreso=True,
):
    """Evalúa cada carpeta ai_* contra el mismo conjunto de imágenes reales."""
    if not Path(dir_reales).is_dir():
        raise FileNotFoundError(f"No se encontró la carpeta de reales: {dir_reales}")
    if not Path(ruta_modelo).is_file():
        raise FileNotFoundError(f"No se encontró el checkpoint: {ruta_modelo}")

    generadores = _listar_generadores(dir_ood)
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)

    filas = []
    errores = []
    for generador in generadores:
        nombre = generador.name
        if progreso:
            print(f"\n=== Evaluando {nombre} ===", file=sys.stderr)
        try:
            resultado = evaluar_modelo(
                str(dir_reales),
                str(generador),
                str(ruta_modelo),
                batch_size=batch_size,
                num_workers=num_workers,
                umbral=umbral,
                device=device,
                recursivo=recursivo,
                progreso=progreso,
            )
        except Exception as exc:
            errores.append({"generador": nombre, "error": str(exc)})
            if progreso:
                print(f"⚠️ {nombre} omitido: {exc}", file=sys.stderr)
            continue

        resumen = resultado["resumen"]
        if resumen["sinteticas"] == 0:
            error = f"La carpeta '{generador}' no contiene imágenes IA válidas."
            errores.append({"generador": nombre, "error": error})
            if progreso:
                print(f"⚠️ {nombre} omitido: {error}", file=sys.stderr)
            continue

        _escribir_csv(resultado["predicciones"], salida / f"{nombre}.csv")
        (salida / f"{nombre}.json").write_text(
            json.dumps(
                _sanitizar_json(resumen),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        filas.append(_fila_resumen(nombre, resumen))

    if not filas:
        detalle = "; ".join(f"{e['generador']}: {e['error']}" for e in errores)
        raise RuntimeError(f"No se pudo evaluar ningún generador. {detalle}")

    _escribir_resumen(filas, salida / "resumen_ood.csv", salida / "resumen_ood.json")
    return {"generadores": filas, "errores": errores, "salida": str(salida)}


def main():
    parser = argparse.ArgumentParser(
        description=(
            "TruePixel: evalúa un checkpoint sobre carpetas OOD. "
            "Cada subcarpeta 'ai_*' se compara contra el mismo conjunto de reales."
        )
    )
    parser.add_argument("--dir_reales", required=True,
                        help="Carpeta con imágenes reales (etiqueta 0).")
    parser.add_argument("--dir_ood", required=True,
                        help="Carpeta que contiene subcarpetas 'ai_*' con imágenes IA.")
    parser.add_argument("--modelo", default=RUTA_MODELO_POR_DEFECTO,
                        help=f"Checkpoint a evaluar (por defecto: {RUTA_MODELO_POR_DEFECTO}).")
    parser.add_argument("--salida", default="resultados_ood",
                        help="Carpeta de salida para CSV/JSON (por defecto: resultados_ood).")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Tamaño de lote para la inferencia (por defecto: 16).")
    parser.add_argument("--num_workers", type=int, default=2,
                        help="Procesos de carga de datos (0 = sin multiproceso).")
    parser.add_argument("--umbral", type=float, default=0.5,
                        help="Umbral de decisión para el reporte base (por defecto: 0.5).")
    parser.add_argument("--sin_recursivo", action="store_true",
                        help="No busca imágenes en subcarpetas de cada generador.")
    parser.add_argument("--json", action="store_true",
                        help="Imprime el resumen en JSON en lugar de la tabla legible.")
    args = parser.parse_args()

    try:
        resultado = evaluar_ood(
            args.dir_reales,
            args.dir_ood,
            args.modelo,
            salida=args.salida,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            umbral=args.umbral,
            recursivo=not args.sin_recursivo,
            progreso=not args.json,
        )
    except Exception as exc:
        print(f"❌ No se pudo evaluar OOD: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(
            json.dumps(
                _sanitizar_json({
                    "version_api": __version__,
                    "generadores": resultado["generadores"],
                    "errores": resultado["errores"],
                    "salida": resultado["salida"],
                }),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
    else:
        _imprimir_resumen(resultado["generadores"])
        if resultado["errores"]:
            print(f"⚠️ Generadores omitidos: {len(resultado['errores'])}")
        print(f"💾 Resultados guardados en '{resultado['salida']}'")


if __name__ == "__main__":
    raise SystemExit(main())
