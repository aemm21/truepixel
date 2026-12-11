import io
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

import torch
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

from checkpoint import cargar_checkpoint
from config import (
    API_KEY,
    CORS_ORIGINS,
    MAX_UPLOAD_BYTES,
    RATE_LIMIT_PER_MINUTE,
    RUTA_MODELO_POR_DEFECTO,
    __version__,
    obtener_veredicto,
    seleccionar_dispositivo,
    transform_inferencia,
    validar_tamano_imagen,
)
from explain import generar_explicaciones
from model import TruePixelNet

_EXPLAIN_LOCK = threading.Lock()
_RATE_LIMIT_LOCK = threading.Lock()
_RATE_LIMIT_EVENTS = defaultdict(deque)
_API_KEY_HEADER = "X-API-Key"
_RATE_LIMIT_WINDOW_SECONDS = 60.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga el modelo al arrancar. Si falla, la API queda en estado degradado (503)."""
    app.state.dispositivo = seleccionar_dispositivo()
    app.state.transform = transform_inferencia()
    app.state.ruta_modelo = os.getenv("TRUEPIXEL_MODEL_PATH", RUTA_MODELO_POR_DEFECTO)
    app.state.modelo = None
    app.state.metadatos = {}
    app.state.error_modelo = None

    modelo = TruePixelNet(pretrained=False).to(app.state.dispositivo)
    try:
        metadatos = cargar_checkpoint(modelo, app.state.ruta_modelo, app.state.dispositivo)
        modelo.eval()
        app.state.modelo = modelo
        app.state.metadatos = metadatos
        print(f"Modelo v{metadatos.get('version', __version__)} cargado desde "
              f"{app.state.ruta_modelo} en {app.state.dispositivo.type}")
    except Exception as exc:
        app.state.error_modelo = str(exc)
        print(f"⚠️ Modelo no disponible ({app.state.ruta_modelo}): {exc}")

    yield

    app.state.modelo = None


app = FastAPI(
    title="TruePixel API",
    description="API Open Source para la detección de imágenes generadas por IA",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _cabeceras_seguridad(request, call_next):
    """Cabeceras defensivas básicas para respuestas de la API."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


def _ip_cliente(request):
    return request.client.host if request.client else "desconocido"


def _aplicar_rate_limit(request):
    """Límite simple en memoria por IP; 0 desactiva el límite."""
    if RATE_LIMIT_PER_MINUTE <= 0:
        return

    ahora = time.monotonic()
    clave = _ip_cliente(request)
    with _RATE_LIMIT_LOCK:
        eventos = _RATE_LIMIT_EVENTS[clave]
        while eventos and ahora - eventos[0] >= _RATE_LIMIT_WINDOW_SECONDS:
            eventos.popleft()
        if len(eventos) >= RATE_LIMIT_PER_MINUTE:
            espera = max(1, int(_RATE_LIMIT_WINDOW_SECONDS - (ahora - eventos[0])))
            raise HTTPException(
                status_code=429,
                detail="Demasiadas solicitudes. Inténtalo de nuevo más tarde.",
                headers={"Retry-After": str(espera)},
            )
        eventos.append(ahora)


def _autorizar(request: Request):
    """Rate limit global y API key opcional para endpoints de inferencia."""
    _aplicar_rate_limit(request)
    if not API_KEY:
        return

    recibida = request.headers.get(_API_KEY_HEADER, "")
    if not secrets.compare_digest(recibida.encode("utf-8"), API_KEY.encode("utf-8")):
        raise HTTPException(
            status_code=401,
            detail="API key ausente o inválida.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


TIPOS_IMAGEN_PERMITIDOS = {
    "image/jpeg", "image/jpg", "image/png", "image/webp",
    "image/bmp", "image/tiff", "application/octet-stream",
}


@app.get("/")
def home():
    return {
        "mensaje": "Bienvenido a TruePixel API. Usa POST /verificar/ para analizar imágenes o POST /explicar/ para ver mapas de calor.",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
        "explicar": "/explicar/",
    }


@app.get("/health")
def health():
    """Estado del servicio y del modelo. Útil para orquestadores y monitoreo."""
    cargado = getattr(app.state, "modelo", None) is not None
    ruta = getattr(app.state, "ruta_modelo", None)
    return {
        "status": "ok" if cargado else "degraded",
        "version": __version__,
        "device": getattr(app.state, "dispositivo", torch.device("cpu")).type,
        "model_loaded": cargado,
        # Solo el nombre del archivo: no expone rutas internas del servidor.
        "model_file": os.path.basename(ruta) if ruta else None,
        "model_version": getattr(app.state, "metadatos", {}).get("version"),
        "error": None if cargado else "modelo_no_disponible",
    }


def _predecir(imagen):
    """Inferencia síncrona; se ejecuta en un threadpool para no bloquear el event loop."""
    tensor = app.state.transform(imagen).unsqueeze(0).to(app.state.dispositivo)
    with torch.no_grad():
        logit = app.state.modelo(tensor)
        probabilidad = torch.sigmoid(logit).item()
    return probabilidad


async def _leer_limitado(archivo: UploadFile):
    contenido = await archivo.read(MAX_UPLOAD_BYTES + 1)
    if len(contenido) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"La imagen supera el tamaño máximo permitido ({MAX_UPLOAD_BYTES} bytes).",
        )
    return contenido


async def _leer_imagen(archivo: UploadFile):
    """Valida tipo, tamaño y dimensiones, y decodifica la imagen subida."""
    if archivo.content_type not in TIPOS_IMAGEN_PERMITIDOS:
        raise HTTPException(
            status_code=415,
            detail=f"Tipo de archivo no soportado: {archivo.content_type}. Sube una imagen JPEG/PNG/WebP/BMP/TIFF.",
        )

    contenido = await _leer_limitado(archivo)
    try:
        imagen = Image.open(io.BytesIO(contenido))
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="El archivo no es una imagen válida.")

    try:
        try:
            validar_tamano_imagen(imagen)
        except ValueError:
            raise HTTPException(status_code=413, detail="La imagen excede el tamaño de píxeles permitido.")

        try:
            return imagen.convert("RGB")
        except (Image.DecompressionBombError, OSError, ValueError):
            raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen.")
    finally:
        imagen.close()


def _asegurar_modelo():
    if getattr(app.state, "modelo", None) is None:
        # No exponemos la ruta ni el error interno del servidor.
        raise HTTPException(
            status_code=503,
            detail="Modelo no disponible. Entrena el modelo con train.py antes de verificar imágenes.",
        )


@app.post("/verificar/", dependencies=[Depends(_autorizar)])
async def verificar_imagen(file: UploadFile = File(...)):
    """
    Recibe una imagen y devuelve el porcentaje de probabilidad de que sea generada por IA.
    """
    _asegurar_modelo()
    imagen = await _leer_imagen(file)

    probabilidad = await run_in_threadpool(_predecir, imagen)
    porcentaje_ia = probabilidad * 100

    return {
        "archivo": file.filename,
        "probabilidad_ia_porcentaje": round(porcentaje_ia, 2),
        "veredicto": obtener_veredicto(probabilidad),
        "version_modelo": getattr(app.state, "metadatos", {}).get("version"),
        "version_api": __version__,
    }


@app.post("/explicar/", dependencies=[Depends(_autorizar)])
async def explicar_imagen(file: UploadFile = File(...), tipo: str = "overlay"):
    """
    Devuelve una imagen PNG con la explicación del veredicto.
    `tipo` puede ser `overlay` (Grad-CAM sobre la imagen) o `espectral` (espectro de Fourier).
    """
    _asegurar_modelo()
    if tipo not in ("overlay", "espectral"):
        raise HTTPException(status_code=400, detail="El parámetro 'tipo' debe ser 'overlay' o 'espectral'.")

    imagen = await _leer_imagen(file)

    def _generar():
        with _EXPLAIN_LOCK:
            tensor = app.state.transform(imagen).unsqueeze(0).to(app.state.dispositivo)
            return generar_explicaciones(app.state.modelo, tensor, imagen)

    explicaciones = await run_in_threadpool(_generar)
    buffer = io.BytesIO()
    explicaciones[tipo].save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png")
