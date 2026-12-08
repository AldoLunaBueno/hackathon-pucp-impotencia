# Guia del Modelo de Downscaling (Cordillera Blanca 27 km -> 3 km)

Este documento resume, en lenguaje claro y con el detalle tecnico justo, como funciona el pipeline de modelado en la rama `luis`, por que se tomaron estas decisiones frente a los datos reales de la competencia, y los pasos exactos para entrenarlo y reproducirlo en **Google Colab Pro (GPU A100 o T4)** o en local.

---

## 1. De que trata el modelo (version directa)

El objetivo es tomar un pronostico climatico global borroso (**GFS**, grilla `17 x 13` a ~27 km) junto con el mapa de elevacion real (**DEM**, grilla `70 x 35` a 3 km) y reconstruir con alta nitidez lo que calcularia el modelo fisico regional **WRF** para 4 variables:

- `RH`: Humedad relativa a 2 m (%)
- `T`: Temperatura a 2 m (Kelvin)
- `U`: Viento oeste-este a 10 m (m/s)
- `V`: Viento sur-norte a 10 m (m/s)

La metrica oficial de Kaggle es un **Skill Score** (mayor es mejor; `0.0` = climatologia, `1.0` = perfecto) evaluado cada 3 horas UTC (`00, 03, 06, 09, 12, 15, 18, 21`):

```text
score = 1 - (RMSE_RH / 25.360 + RMSE_T / 2.0652 + RMSE_U / 2.6776 + RMSE_V / 2.0876) / 4
```

Todas las reglas de la hackaton se respetan al 100%:
- Solo se usan los 4 archivos oficiales de Kaggle (`train.npz`, `test.npz`, `static.npz`, `sample_submission.csv`).
- El notebook `train/submission_notebook.ipynb` es autocontenido, reproducible de principio a fin y exporta un unico archivo de pesos (`models/plan_bundle.pt`) que luego carga la aplicacion web en `app/`.

---

## 2. La idea principal del diseno (y por que supera al starter)

El starter oficial (`~0.427` en Public LB) entrena una CNN pequena que predice anomalias sobre la climatologia promedio de febrero a junio usando solo 3 horas pasadas. Al analizar la data real detectamos 5 problemas concretos y construimos la solucion alrededor de cada uno:

### A. Ancla fisica anti-cambio de estacion (feb-jun -> jul-ago)
- En `train.npz` (febrero a junio) el clima pasa de temporada de lluvias (`RH ~82%`, `T ~16 C`) a invierno seco (`RH ~74%` en junio). En `test.npz` (julio a agosto) es pleno invierno seco (`RH ~70%`, `T ~13.7 C`, vientos del este mas fuertes).
- Si la red predice sobre la climatologia promedio de feb-jun, arrastra un sesgo estacional fuerte hacia julio-agosto (y hacia diciembre cuando la app corra en vivo).
- **Solucion:** anclamos la prediccion al pronostico GFS interpolado a `70 x 35`, ajustando la temperatura por el gradiente real de altura medido en los datos (`-3.45 K/km` respecto al relieve suavizado del GFS), mas la **climatologia del residual horario** `E[WRF - ancla | hora]`.
- Resultado: esta base fisica sola, **sin entrenar ninguna red neuronal**, ya obtiene `+0.316` en el holdout de junio y `+0.366` en validacion cruzada (frente a `+0.153` / `+0.211` de la climatologia estandar).

### B. Contexto temporal bidireccional (`-12 h` a `+12 h`)
- GFS suele tener desfases horarios respecto a WRF (en los datos reales, el viento `V` tiene su maxima correlacion en `t-1 h`, y las horas futuras `+1 h`, `+2 h` aportan senal casi tan fuerte como `t`).
- Usamos una ventana de 11 pasos temporales: `(-12, -6, -3, -2, -1, 0, +1, +2, +3, +6, +12)`, con fallback automatico si falta alguna hora por huecos en la serie.
- Es 100% valido en Kaggle (`test.npz` tiene las 792 horas continuas) y 100% compatible con el producto real (`app/gfs_forecast.py` descarga pronosticos completos de 48 h o mas de golpe).

### C. Ingenieria fisica y topografica (sin datos externos)
Todo se calcula en NumPy/PyTorch puro a partir de `X` y `static.npz`:
- **21 canales estaticos del relieve (`70 x 35`):** elevacion, diferencia de elevacion a 3 escalas (9, 27 y 45 km), gradientes `dz/dx` y `dz/dy`, pendiente, orientacion de ladera (`cos/sin aspect`), curvatura (laplaciano: el aire frio se acumula en valles concavos), rugosidad local, coordenadas y **exposicion/proteccion topografica (indice Winstral) en 8 direcciones cardinales** (clave para saber si un pico frena o canaliza el viento).
- **25 canales derivados del GFS (`17 x 13`):** punto de rocio (Magnus-Tetens), deficit de presion de vapor (`VPD`), velocidad del viento, divergencia y vorticidad (corrigiendo que en GFS la fila 0 es el norte y en WRF la fila 0 es el sur), gradientes espaciales, tendencias temporales de 2 h y 6 h, y contrastes sinopticos costa-selva y norte-sur.
- **13 canales de interaccion dinamica `GFS x Relieve x Sol` (`70 x 35`):** temperatura adiabatica local, forzamiento orografico (`U*dz/dx + V*dz/dy`, viento que sube o baja ladera), canalizacion paralela al valle, insolacion solar en laderas este/oeste segun la hora y proteccion topografica alineada con la direccion exacta del viento de esa hora.

### D. Dos expertos especializados + dos familias arquitectonicas complementarias
En los datos reales, el viento (`U, V`) concentra mas del **62% del error normalizado** del leaderboard y obedece fisica distinta a `T` y `RH`. Por eso separamos el problema en **2 expertos**, y cada experto se entrena con **2 arquitecturas complementarias**:

1. **Experto Termodinamico (`RH, T`):**
   - Entrenado con perdida alineada al Skill Score oficial + consistencia termodinamica de punto de rocio (Magnus-Tetens) + perdida de gradientes espaciales de temperatura (para no suavizar bordes bruscos entre valles y nevados).
2. **Experto de Viento Orogratico (`U, V`):**
   - Entrenado con perdida alineada al Skill Score oficial + perdida sobre la magnitud vectorial del viento (para no subestimar rafagas) + consistencia espacial de divergencia y vorticidad.
   - Incluye una atenuacion fisica sin parametros en las `00 UTC`, ya que en la data real descubrimos que WRF se reinicializa diariamente a las `00 UTC` desde GFS (donde el error de viento de GFS baja 5x respecto a las demas horas).

Y dentro de cada experto entrenamos **2 familias con sesgos inductivos distintos**:
- **Familia A (`unet`):** U-Net de 3 escalas con `GroupNorm` (estable ante cambio de estacion), bloques residuales `CBAM`, atencion global 2D en el cuello de botella y bloques espectrales 2D agrupados tipo **AFNO/Fourier** en viento para ondas de montana (`ThermoExpertNet` ~2.54M params, `WindExpertNet` ~4.07M params).
- **Familia B (`dilated`):** Red residual dilatada a **resolucion nativa `70 x 35` sin pooling** (`dilations = 1, 2, 4, 8, 4, 2, 1`, `FullResDilatedThermoNet` ~0.83M params, `FullResDilatedWindNet` ~1.13M params). Al no hacer downsampling, conserva detalles muy finos de 3 km que la U-Net tiende a suavizar.

### E. Validacion temporal purgada (5-Fold) y mezcla optima por variable
- Dividimos el entrenamiento en **5 bloques temporales contiguos** (nunca aleatorio) dejando un **buffer de purga de 24 horas** entre train y validacion para que las ventanas de `+-12 h` no tengan fuga de datos.
- En cada epoca se mantiene un **EMA** (promedio movil exponencial de pesos) y se guarda el mejor checkpoint evaluado exclusivamente en horas cada 3 h con los denominadores oficiales de Kaggle.
- Al terminar los 5 folds, el codigo busca automaticamente en las predicciones Out-of-Fold (OOF) el peso convexo optimo `w` en `[0, 1]` para cada variable (`RH, T, U, V`) combinando `unet` y `dilated`. Por convexidad del RMSE, esta mezcla nunca empeora respecto a la mejor familia individual y reduce la varianza.
- Todo el ensamble (5 folds x 2 familias x 2 expertos = 20 redes) se guarda en un solo archivo `models/plan_bundle.pt` en `float16` (~88-95 MB, debajo del limite de 100 MB de GitHub, sin estado del optimizador).

### Referencia de progreso ya medido en local (holdout purgado de junio)
- Climatologia estandar: `0.1525`
- Ancla fisica + climatologia residual (sin red neuronal): `0.3159`
- Starter oficial (referencia): `~0.427`
- Notebook publico `v3` (ensamble 3 semillas): `0.4617` (`RH=8.77, T=0.951, U=1.618, V=1.551`)
- Nuestro modelo `unet` con **1 sola semilla** (sin `dilated` ni 5-fold): **`0.47235`** (`RH=8.97, T=0.875, U=1.615, V=1.524`)
- Blend de solo 2 semillas en holdout: **`0.47625`** (`RH=8.88, T=0.860, U=1.612, V=1.517`)

Con 5 folds cubriendo el 100% de la data (incluyendo las ultimas 2 semanas de junio) mas la 2da familia `dilated` y el ajuste de `00 UTC`, se espera un salto adicional importante tanto en OOF como en Public/Private LB.

---

## 3. Estructura de archivos en `train/`

```text
train/
├── submission_notebook.ipynb   # Notebook 100% autocontenido para Colab Pro / Kaggle (entregable oficial)
├── run_plan.py                 # Script CLI para ejecutar entrenamientos o ablaciones en local
└── plan/                       # Paquete modular (misma logica exacta que el notebook)
    ├── __init__.py
    ├── config.py               # Hiperparametros (PlanConfig) y constantes oficiales
    ├── physics.py              # Topografia (21 ch), derivados GFS (25 ch), interacciones (13 ch) y ancla
    ├── dataset.py              # Ventanas bidireccionales, 5-fold purgado y metrica oficial
    ├── models.py               # ThermoExpertNet, WindExpertNet, FullResDilatedThermoNet, FullResDilatedWindNet
    ├── losses.py               # Perdidas alineadas al Skill Score + terminos physics-informed
    ├── engine.py               # Entrenamiento AMP + EMA, optimizacion OOF de pesos y export de bundle
    └── inference.py            # Clase PlanPredictor (para Kaggle y para app/) + validador de submission
```

---

## 4. Guia paso a paso para ejecutarlo en Google Colab Pro

El archivo `train/submission_notebook.ipynb` es **100% autocontenido**: no necesita copiar la carpeta `train/plan/`. Solo necesita el notebook y los 4 archivos oficiales de Kaggle en `data/`.

### Paso 1: Abrir el notebook en Google Colab
Tienes 2 formas:
- **Desde GitHub (mas rapido):** abre https://colab.research.google.com -> pestana **GitHub** -> pega la URL del repositorio -> selecciona la rama **`luis`** -> abre `train/submission_notebook.ipynb`.
- **Subiendo el archivo:** descarga `train/submission_notebook.ipynb` del repo y en Colab ve a **Archivo -> Subir cuaderno**.

### Paso 2: Activar la GPU A100 (o T4)
1. En el menu superior de Colab: **Entorno de ejecucion -> Cambiar tipo de entorno de ejecucion**.
2. En **Acelerador de hardware**, elige **GPU A100** (recomendado con Colab Pro; toma ~15-20 min en total). Si no esta disponible, **L4** (~25-30 min) o **T4** (~50-60 min) tambien funcionan sin tocar nada (el pico de memoria es apenas ~1.5 GB de VRAM).
3. Haz clic en **Guardar** y luego en **Conectar** (arriba a la derecha).

### Paso 3: Colocar la data oficial en `data/`
El notebook busca automaticamente `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` dentro de `data/` (o en la carpeta actual). Agrega una **celda de codigo nueva al inicio del notebook** usando la opcion que te resulte mas comoda:

#### Opcion A (Recomendada): Desde Google Drive
Sube los 4 archivos a una carpeta en tu Google Drive (por ejemplo `Mi unidad/hackathon_pucp_data/`) y corre esta celda en Colab:

```python
from google.colab import drive
from pathlib import Path
import shutil

drive.mount("/content/drive")

src = Path("/content/drive/MyDrive/hackathon_pucp_data")  # ajusta si usaste otro nombre
dst = Path("/content/data")
dst.mkdir(parents=True, exist_ok=True)

for fname in ["train.npz", "test.npz", "static.npz", "sample_submission.csv"]:
    target = dst / fname
    if not target.exists():
        shutil.copy2(src / fname, target)

print("Archivos listos en /content/data:", sorted(p.name for p in dst.iterdir()))
```

#### Opcion B: Descargar directo con la API de Kaggle (`kaggle.json`)
1. En Kaggle (https://www.kaggle.com/settings -> seccion **API** -> **Create New Token**) descarga tu archivo `kaggle.json`.
2. Ejecuta esta celda en Colab y sube `kaggle.json` cuando aparezca el selector:

```python
from google.colab import files
import os

uploaded = files.upload()  # selecciona kaggle.json
os.makedirs("/root/.kaggle", exist_ok=True)
os.replace("kaggle.json", "/root/.kaggle/kaggle.json")
os.chmod("/root/.kaggle/kaggle.json", 0o600)

!pip -q install kaggle
!mkdir -p /content/data
!kaggle competitions download -c hackathon-ia-pucp-2026 -p /content/data
!unzip -o /content/data/hackathon-ia-pucp-2026.zip -d /content/data
!rm -f /content/data/hackathon-ia-pucp-2026.zip
!ls -lh /content/data
```

### Paso 4: Verificar configuracion antes de lanzar (Celda 1 del notebook)
En la primera celda de codigo veras:

```python
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IS_KAGGLE = Path("/kaggle/working").exists()
QUICK = os.environ.get("QUICK") == "1"
MODE = os.environ.get("PLAN_MODE", "cv")  # "holdout", "cv", or "cv_recency"
```

- **Antes de la corrida real (opcional, 1 minuto):** puedes poner temporalmente `QUICK = True` para verificar que toda la tuberia corre de inicio a fin sin errores.
- **Para el entrenamiento final:** asegurate de dejar:
  - `QUICK = False`
  - `MODE = "cv"` (corre 5-Fold Purged CV con las 2 familias `unet` + `dilated`, optimiza los pesos OOF por variable y genera el bundle + `submission.csv`).
  - *(Nota: si luego quieren una segunda corrida con ponderacion hacia meses secos, solo cambian `MODE = "cv_recency"`).*

### Paso 5: Ejecutar todo de principio a fin
1. Menu superior: **Entorno de ejecucion -> Ejecutar todas** (`Ctrl + F9`).
2. **No cierres la pestana** mientras corre (~15-20 min en A100). Veras el progreso por fold y epoca:
   - `[fold0 | unet/thermo] ...` y `[fold0 | unet/wind] ...`
   - `[fold0 | dilated/thermo] ...` y `[fold0 | dilated/wind] ...`
   - Asi hasta `fold4`.
3. Al final del entrenamiento revisa estas 4 lineas clave en la salida:
   - `[FAMILY OOF | unet   ] official_3h=...` (score OOF de la familia U-Net sola)
   - `[FAMILY OOF | dilated] official_3h=...` (score OOF de la familia Dilated sola)
   - `[OOF BLEND WEIGHTS] ...` (pesos optimos elegidos para `RH, T, U, V`)
   - `[OVERALL OOF] official_3h=...` (score final del ensamble; debe superar a ambas familias individuales)
4. La ultima celda verifica automaticamente:
   - Que `models/plan_bundle.pt` recarga bien en `PlanPredictor` (`max_abs_diff < 0.08`) y mide el tiempo de inferencia para 24 horas (dato necesario para `REPORTE_PRODUCTO.md`).
   - Que `submission.csv` tiene exactamente `646,800` filas, IDs identicos a `sample_submission.csv`, 0 NaNs y rangos fisicos validos.

### Paso 6: Guardar y descargar los 3 entregables desde Colab
Al terminar, guarda estos 3 archivos (puedes copiarlos directo a Google Drive con una celda al final para no perderlos si se desconecta Colab):

```python
import shutil
from pathlib import Path

out_drive = Path("/content/drive/MyDrive/hackathon_pucp_outputs")
out_drive.mkdir(parents=True, exist_ok=True)

shutil.copy2("/content/submission.csv", out_drive / "submission.csv")
shutil.copy2("/content/models/plan_bundle.pt", out_drive / "plan_bundle.pt")
shutil.copy2("/content/outputs_plan/plan_cv_summary.json", out_drive / "plan_cv_summary.json")
print("Respaldado en Drive:", list(out_drive.iterdir()))
```

Y ademas:
1. Sube **`submission.csv`** a la competencia en Kaggle (pestana *Submit Predictions*).
2. Descarga **`plan_bundle.pt`** y copialo en `models/plan_bundle.pt` del repositorio (pesa ~88-95 MB, entra directo en GitHub).
3. En Colab haz **Archivo -> Descargar -> Descargar .ipynb** (con todas las salidas de las celdas guardadas) y reemplaza `train/submission_notebook.ipynb` en el repositorio. *(Antes de subirlo al repo, borra cualquier celda temporal que tenga rutas personales de Drive si la agregaste, o dejala comentada, para que corra limpio tanto en Kaggle como en local).*

---

## 5. Como ejecutarlo en local (opcional)

Con el entorno virtual activado (`source .venv/bin/activate`) y la data oficial en `data/`:

```bash
# Prueba rapida (2 epocas, ~2 min en RTX 3050)
python train/run_plan.py --mode holdout --quick

# Validacion rapida en el bloque de junio (1 fold, ambas familias)
python train/run_plan.py --mode holdout

# Entrenamiento completo 5-fold (ambas familias + bundle + submission.csv)
python train/run_plan.py --mode cv
```

---

## 6. Como se conectara despues con la aplicacion web (`app/`)

Cuando empiecen la aplicacion web esta noche, cargar exactamente los mismos pesos de la submission final toma solo unas lineas usando `PlanPredictor`:

```python
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("train").resolve()))
from app.gfs_forecast import get_gfs_forecast
from plan.inference import PlanPredictor

static = dict(np.load("data/static.npz"))
predictor = PlanPredictor(Path("models/plan_bundle.pt"), static)

# Pedir 12h pasadas y 12h extra futuras para cubrir la ventana bidireccional [-12..+12]
X_gfs, times = get_gfs_forecast(forecast_hours=60, past_hours=12, cache_path="app/gfs_cache.npz")
Y_pred = predictor.predict(X_gfs, times)  # (H, 70, 35, 4) -> [RH %, T K, U m/s, V m/s], fila 0 = sur
```

De esta manera, la app web usa exactamente los mismos pesos de Kaggle sin duplicar codigo ni recalcular transformaciones.
