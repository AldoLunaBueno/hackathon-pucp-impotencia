# PachaQaway · Clima andino a 3 km

**Alertas de helada, viento y humedad para agricultores y ganaderos de la Cordillera Blanca (Áncash).**
Hackathon IA PUCP 2026 · DSC PUCP × Grupo IA PUCP

| | |
|---|---|
| **Aplicativo desplegado** | [PEGAR LINK DE LA DEMO] |
| **Video pitch (máx. 5 min)** | [PEGAR LINK DEL VIDEO] |
| **Equipo** | [NOMBRE DEL EQUIPO EN KAGGLE / LUMA] |
| **Integrantes** | [Nombre 1], [Nombre 2], [Nombre 3], [Nombre 4] |
| **Reporte para el jurado** | [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md) |

## ¿Qué es y para quién?

En la Cordillera Blanca puede haber hasta 20 °C de diferencia, a la misma hora, entre un valle y un nevado. Los pronósticos globales (GFS) ven la zona en celdas de ~27 km: un solo número para un valle, una puna y una cumbre. Un agricultor de Huaraz, Carhuaz o Chavín no puede saber con eso si **esta noche** helará en su chacra.

**PachaQaway** (*pacha* = tiempo/tierra, *qaway* = mirar, en quechua) toma el pronóstico GFS de las próximas 48 horas, lo baja a **3 km** con un modelo de IA que aprendió del modelo físico WRF y del relieve, y lo convierte en decisiones concretas para el campo:

- **Alerta de helada por cultivo** (papa, maíz, quinua, ganado) con umbrales propios, la hora de la mínima y las horas bajo el umbral.
- **Qué hacer**: tarjetas de acción (por ejemplo, riego ligero y cobertura antes de la noche) y la **mejor ventana para fumigar**, según el viento.
- **Riesgo de rancha y hongos** a partir de la humedad prevista.
- **Mapa interactivo** con capas de temperatura, helada, humedad y viento. Se puede alternar entre la **IA de 3 km** y el **GFS original** para ver la diferencia, y tocar cualquier punto del mapa.
- **18 comunidades** del Callejón de Huaylas, Conchucos y alta montaña ya ubicadas en la grilla, más cualquier punto elegido en el mapa.
- **Asistente conversacional** en **español, quechua ancashino e inglés**, que responde usando los números reales del pronóstico.
- **Accesibilidad**: texto grande, lectura en voz alta del resumen, interfaz con pestañas pensada para celular y manifiesto PWA.
- **Caso histórico**: la helada del 24 de junio de 2024, para ver cómo se comporta el modelo en un evento real.

## Cómo ejecutarlo en local

**Requisitos:** Python 3.10 o superior, Node.js 18 o superior (con `npm`) y unos 2 GB libres (PyTorch en versión CPU).

```bash
git clone https://github.com/AldoLunaBueno/hackathon-pucp-impotencia.git
cd hackathon-pucp-impotencia
python run.py          # alternativa: make up
```

Abre <http://localhost:8000>. La **primera vez** crea el entorno `.venv`, instala las dependencias y compila el frontend; puede tardar varios minutos. Las siguientes veces arranca directo.

Opciones de `run.py`: `--port 8080`, `--device cpu`, `--rebuild-web` (recompila el frontend) y `--clean` (borra `.venv` y `app/web/dist`).

### Pronóstico en vivo y datos

- El repositorio incluye un **snapshot** (`app/web/public/data/forecast_snapshot.json`) generado con los pesos finales. Gracias a él, la app abre sin descargar nada.
- Para el **pronóstico en vivo**, el servidor descarga el GFS de Open-Meteo (gratis, sin clave), lo pasa por `models/modelo.pt` y lo guarda en caché 2 horas. Necesita internet y `data/static.npz` de la competencia (ver [`data/README.md`](data/README.md)). Si algo falla, la app usa el snapshot.
- Regenerar el snapshot a mano: `python app/generate_forecast.py`.

### Asistente con Gemini (opcional)

Sin configurar nada, el asistente responde con un motor local basado en reglas, en los tres idiomas. Si defines `GEMINI_API_KEY`, usa Gemini con el pronóstico como contexto (si la llamada falla, vuelve al motor local). La clave **nunca** va en el código:

```bash
export GEMINI_API_KEY="tu-clave"        # Windows (PowerShell): $env:GEMINI_API_KEY="tu-clave"
python run.py
```

### Despliegue en Vercel

`vercel.json` ya define la compilación del frontend (`app/web`) y `api/chat.js` es la función del asistente. Importa el repositorio en Vercel y, si quieres Gemini, agrega la variable `GEMINI_API_KEY`. En Vercel **no corre el servidor Python**, así que el sitio muestra el último snapshot (el campo `generated_at_utc` indica de cuándo es); el pronóstico en vivo requiere ejecutarlo en local.

### Desarrollo del frontend

```bash
cd app/web && npm install && npm run dev     # http://localhost:5173, con proxy a /api en el puerto 8000
```

## Cómo funciona

```text
GFS (Open-Meteo, 17×13, ~27 km)
        │  11 instantes (−12 … +12 h) + variables derivadas del GFS y del relieve
        ▼
Modelo de 3 km  (models/modelo.pt)
   ├─ Base física: interpolación GFS + gradiente de −3.45 K/km + climatología horaria
   ├─ PixelRidge (regresión ridge por píxel sobre componentes principales del GFS)
   └─ 3 familias neuronales × 3 semillas, cada una con experto termodinámico (RH, T) y de viento (U, V)
        │  mezcla con pesos por variable
        ▼
Mapas de 3 km (70×35): humedad, temperatura, viento U y V
        │  agro_engine.py: comunidades, cultivos, umbrales de helada, ventana de fumigación, rancha
        ▼
App web (React + Leaflet) y asistente en español / quechua / inglés
```

**Detalle del modelo.** Es el mismo `models/modelo.pt` que generó la submission de Kaggle y que usa el producto. Combina una base física anclada en el gradiente adiabático empírico de −3.45 K/km (con reinicio diario de WRF a las 00 UTC), una regresión por píxel (`PixelRidge`) y tres familias neuronales: `convgru_unet` (ConvGRU bidireccional + atención cruzada + U-Net), `fullres_dilated` (resolución nativa 70×35 con convoluciones dilatadas) y `convnext_vit` (ConvNeXt + ViT). Cada miembro tiene un experto para RH y T y otro para el viento. Los pesos de la mezcla se ajustaron por variable con validación causal de origen rodante (3 bloques de mayo–junio, con purga de 24 horas). Puntaje de validación guardado en el checkpoint: **0.4906**.

## Reproducir el entrenamiento

El notebook reproducible es [`train/submission_notebook.ipynb`](train/submission_notebook.ipynb). Usa **solo la data oficial de Kaggle** (en `data/`), tiene semillas fijas y genera `submission.csv` y `models/modelo.pt`. Se corre de principio a fin con **GPU** (Kaggle o Colab); con `QUICK=1` hace una prueba rápida de 3 épocas.

Alternativas:

- **Colab Pro (A100):** [`train/colab_a100_master.ipynb`](train/colab_a100_master.ipynb), de punta a punta (el propio notebook estima unos 12–15 minutos).
- **Línea de comandos:** `python train/train_a100.py --stage all --data-dir data`.

## Estructura del repositorio

```text
├── run.py · Makefile            ← instalan y levantan todo (python run.py / make up)
├── requirements.txt             ← dependencias de Python
├── vercel.json · api/chat.js    ← despliegue en Vercel y función del asistente
├── app/
│   ├── server.py                ← servidor local: pronóstico en vivo y chat
│   ├── generate_forecast.py     ← GFS actual + modelo → snapshot JSON
│   ├── downscaler.py            ← inferencia del modelo (física, PixelRidge, redes)
│   ├── agro_engine.py           ← comunidades, cultivos, umbrales y asistente
│   ├── gfs_forecast.py          ← descarga del GFS desde Open-Meteo (plantilla del reto)
│   ├── ejemplo_producto.py      ← ejemplo mínimo de la plantilla (PachaQaway no lo usa)
│   └── web/                     ← frontend React + Vite + Leaflet
├── train/
│   ├── submission_notebook.ipynb   ← entrenamiento reproducible → submission.csv
│   ├── colab_a100_master.ipynb     ← pipeline en Colab A100
│   ├── train_a100.py · models_zoo.py
│   └── starter_notebook.ipynb      ← starter original del reto
├── models/modelo.pt             ← pesos finales (91.5 MB, menos del límite de 100 MB de GitHub)
└── data/                        ← aquí se baja la data de Kaggle (no se sube a GitHub)
```

## Datos y reglas

- El modelo se entrenó **solo con la data oficial de la competencia**. El GFS de Open-Meteo se usa únicamente como entrada en vivo del producto.
- No hay claves en el código: el asistente lee `GEMINI_API_KEY` de una variable de entorno.
- El producto carga **los mismos pesos** (`models/modelo.pt`) con los que se compitió en Kaggle.
- Limitaciones y próximos pasos: sección 6 de [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md).

## Referencia

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143

La data de la competencia fue reprocesada para el reto: no se comparan los resultados con las métricas del paper.
