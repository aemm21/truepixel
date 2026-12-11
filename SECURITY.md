# Política de seguridad

TruePixel es un proyecto open source y gratuito. Nos tomamos en serio la
seguridad de la API, la carga de checkpoints y el procesamiento de imágenes.

## Versiones soportadas

| Versión | Soporte de seguridad |
| --- | --- |
| 3.3.x | Sí |
| < 3.3 | No |

## Cómo reportar una vulnerabilidad

No abras un issue público para vulnerabilidades de seguridad. Usa la función
**Report a vulnerability** de GitHub en la pestaña **Security** del repositorio
(GitHub Security Advisories), que permite una conversación privada con los
mantenedores.

Incluye, si es posible:

- versión de TruePixel y sistema operativo;
- pasos para reproducir el fallo;
- impacto esperado (por ejemplo, ejecución remota, fuga de datos, DoS);
- una prueba de concepto mínima, sin datos personales ni secretos reales.

Confirmaremos la recepción y daremos una estimación inicial de forma voluntaria
y según disponibilidad del mantenedor. No prometemos plazos de SLA.

## Alcance

Se consideran vulnerabilidades de seguridad:

- ejecución de código o carga insegura de checkpoints;
- bypass de autenticación o del rate limit de la API;
- path traversal, zip-slip o escritura arbitraria de archivos;
- decompression bombs, agotamiento de memoria o DoS por entradas maliciosas;
- inyección en CSV/JSON, XSS o fugas de rutas internas;
- dependencias con vulnerabilidades conocidas y explotables en el proyecto.

Quedan fuera del alcance:

- falsos positivos o negativos del modelo (son limitaciones de calidad, no de
  seguridad);
- ataques de ingeniería social o phishing;
- vulnerabilidades en datasets o servicios de terceros no incluidos aquí.

## Despliegue público recomendado

Si publicas una instancia de la API:

1. Define `TRUEPIXEL_API_KEY` y exige la cabecera `X-API-Key`.
2. Restringe `TRUEPIXEL_CORS_ORIGINS` a tus dominios; no uses `*` en producción.
3. Coloca la API detrás de un reverse proxy con TLS, límites de tamaño y rate
   limiting por IP.
4. Mantén `TRUEPIXEL_RATE_LIMIT_PER_MINUTE` activo (60/min por defecto). El
   límite en memoria es por proceso; con varios workers añade límites en el
   proxy.
5. Ejecuta el contenedor como usuario sin privilegios y no montes el socket de
   Docker.
6. Verifica la integridad de los checkpoints antes de cargarlos y no aceptes
   pesos de fuentes no confiables.
7. Mantén las dependencias actualizadas y revisa avisos de seguridad. Se exige
   `torch>=2.13.0` y `torchvision>=0.28.0` por vulnerabilidades conocidas de
   ejecución remota de código al cargar checkpoints.

## Buenas prácticas para contribuciones

- No incluyas credenciales, tokens, rutas personales ni datasets privados.
- No subas pesos `.pth`/`.pt` al repositorio.
- Añade tests para cualquier corrección relacionada con seguridad.
- Evita registrar el contenido de las imágenes o datos personales en logs.
