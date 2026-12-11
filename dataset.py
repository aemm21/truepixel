import os
import warnings

from PIL import Image
import torch
from torch.utils.data import Dataset

from config import EXTENSIONES_VALIDAS, transform_inferencia, validar_tamano_imagen


class TruePixelDataset(Dataset):
    def __init__(
        self,
        directorio_real,
        directorio_ia,
        transform=None,
        recursivo=False,
        devolver_ruta=False,
        validar=True,
    ):
        """
        Inicializa el dataset leyendo las rutas de las imágenes.

        Args:
            directorio_real: carpeta con imágenes reales (etiqueta 0).
            directorio_ia: carpeta con imágenes sintéticas (etiqueta 1).
            transform: transformación opcional de torchvision.
            recursivo: si True, busca imágenes en subcarpetas.
            devolver_ruta: si True, __getitem__ también devuelve la ruta de la imagen.
            validar: si True, descarta al iniciar imágenes corruptas o demasiado grandes.
        """
        self.rutas_imagenes = []
        self.etiquetas = []
        self.devolver_ruta = devolver_ruta

        # Validar que las carpetas existan para evitar errores
        if not os.path.exists(directorio_real):
            raise FileNotFoundError(f"¡Atención! No se encontró la carpeta de reales: {directorio_real}")
        if not os.path.exists(directorio_ia):
            raise FileNotFoundError(f"¡Atención! No se encontró la carpeta de sintéticas: {directorio_ia}")

        # 1. Cargar imágenes reales (Etiqueta = 0)
        for ruta in self._listar_imagenes(directorio_real, recursivo):
            self.rutas_imagenes.append(ruta)
            self.etiquetas.append(0.0)  # 0.0 significa "Real"

        # 2. Cargar imágenes generadas por IA (Etiqueta = 1)
        for ruta in self._listar_imagenes(directorio_ia, recursivo):
            self.rutas_imagenes.append(ruta)
            self.etiquetas.append(1.0)  # 1.0 significa "Sintética/IA"

        if validar:
            self._descartar_invalidas()

        # --- VALIDACIÓN ---
        if len(self.rutas_imagenes) == 0:
            raise ValueError(
                f"\n¡Atención! Las carpetas están vacías o las imágenes no tienen un formato válido "
                f"({', '.join(EXTENSIONES_VALIDAS)}).\n"
                f"Asegúrate de agregar al menos una imagen en '{directorio_real}' y otra en '{directorio_ia}'."
            )

        # 3. Transformaciones
        self.transform = transform if transform else transform_inferencia()

    @staticmethod
    def _listar_imagenes(directorio, recursivo):
        """Devuelve rutas de imagen ordenadas (deterministas) y filtra por extensión."""
        rutas = []
        if recursivo:
            for raiz, _, archivos in os.walk(directorio):
                for archivo in sorted(archivos):
                    rutas.append(os.path.join(raiz, archivo))
        else:
            for archivo in sorted(os.listdir(directorio)):
                ruta = os.path.join(directorio, archivo)
                if os.path.isfile(ruta):
                    rutas.append(ruta)

        return [ruta for ruta in rutas if ruta.lower().endswith(EXTENSIONES_VALIDAS)]

    @staticmethod
    def _imagen_valida(ruta):
        """Comprueba que la imagen se pueda abrir, no exceda el límite y no esté truncada."""
        try:
            with Image.open(ruta) as imagen:
                validar_tamano_imagen(imagen)
                imagen.verify()
            return True
        except Exception:
            return False

    def _descartar_invalidas(self):
        """Elimina imágenes corruptas o enormes antes de crear el DataLoader.

        Así evitamos sustituir una imagen por otra del dataset, lo que duplicaría
        muestras y alteraría el balance de clases durante el entrenamiento.
        """
        rutas_validas, etiquetas_validas = [], []
        omitidas = 0
        for ruta, etiqueta in zip(self.rutas_imagenes, self.etiquetas):
            if self._imagen_valida(ruta):
                rutas_validas.append(ruta)
                etiquetas_validas.append(etiqueta)
            else:
                omitidas += 1

        self.rutas_imagenes = rutas_validas
        self.etiquetas = etiquetas_validas
        if omitidas:
            warnings.warn(
                f"Se omitieron {omitidas} imágenes corruptas o demasiado grandes.",
                RuntimeWarning,
                stacklevel=2,
            )

    def __len__(self):
        return len(self.rutas_imagenes)

    def __getitem__(self, idx):
        ruta_img = self.rutas_imagenes[idx]
        etiqueta = self.etiquetas[idx]
        try:
            with Image.open(ruta_img) as imagen:
                validar_tamano_imagen(imagen)
                imagen = imagen.convert('RGB')
            imagen_tensor = self.transform(imagen)
        except Exception as exc:
            raise RuntimeError(f"No se pudo cargar la imagen '{ruta_img}': {exc}") from exc

        etiqueta_tensor = torch.tensor([etiqueta], dtype=torch.float32)
        if self.devolver_ruta:
            return imagen_tensor, etiqueta_tensor, ruta_img
        return imagen_tensor, etiqueta_tensor
