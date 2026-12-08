# Estrategia para mejorar el score de la submission

## Objetivo y alcance

Maximizar el skill score de Kaggle en las horas evaluadas cada 3 horas, acercándolo a 1. El score perfecto es 1; la climatología tiene score 0 y un modelo peor que esa referencia puede tener score negativo. No es responsable prometer un score cercano a 1 sin resultados de validación: el problema es un downscaling espacial de GFS (~27 km) a WRF (~3 km), y parte del detalle local no está determinado por la entrada.

Esta estrategia se basa en el estado actual del repositorio. Ya hay un pipeline experimental en [`train/train_a100.py`](./train/train_a100.py), arquitecturas y pérdida oficial en [`train/models_zoo.py`](./train/models_zoo.py), y preprocesamiento/métrica en [`app/downscaler.py`](./app/downscaler.py). Por eso, el primer paso no es añadir otra arquitectura, sino verificar el pipeline y medir qué componentes mejoran realmente una validación que represente el test.

## Qué optimiza la competencia

La métrica implementada en `compute_skill_score` es:

```text
score = 1 - mean(
    RMSE_RH / 25.360,
    RMSE_T  / 2.0652,
    RMSE_U  / 2.6776,
    RMSE_V  / 2.0876
)
```

Los RMSE se calculan sobre todos los píxeles y horas de evaluación (00, 03, …, 21 UTC). Las cuatro variables pesan igual después de normalizarse; por tanto, un gran avance en RH no debe ocultar un retroceso en viento o temperatura. En cada experimento hay que registrar el score total y el RMSE por variable, usando exactamente la métrica oficial y las unidades del target.

## Hallazgo que debe resolverse antes de confiar en la validación

`make_temporal_folds` en `train/train_a100.py` retira el bloque validado y un embargo de 12 horas del entrenamiento, pero incluye muestras **posteriores** al bloque. Eso evita parte de la autocorrelación local, pero no simula la submission: el test ocurre después de todo el train (julio–agosto, frente a train hasta junio).

Antes de comparar modelos:

1. Usar validación de origen rodante: para cada bloque de validación, entrenar solo con tiempos anteriores a su inicio menos el embargo. No incluir fechas futuras respecto al bloque.
2. Reservar como validación principal el bloque más reciente disponible (por ejemplo, las últimas dos semanas de junio) y conservar bloques anteriores para comprobar estabilidad.
3. Filtrar la puntuación y la selección por las horas oficiales de 3 h, como hace la métrica de Kaggle.
4. Calcular features temporales sin cruzar particiones ni usar targets de validación. Verificar los bordes de ventanas y los huecos en `times`.

Los folds temporales existentes pueden servir para comparar con resultados anteriores, pero sus scores no deben presentarse como una estimación fiable del rendimiento futuro hasta corregir el entrenamiento post-validación.

## Plan de trabajo priorizado

### 1. Fijar una referencia reproducible

- Ejecutar la métrica oficial sobre la climatología, el starter CNN y las predicciones ya implementadas: prior físico, `PerPixelAffineAnchor` y `MultiScalePixelRidge`.
- Confirmar para cada baseline que se usa el orden correcto de variables y orientación de grillas. GFS tiene fila 0 al norte; WRF/DEM, fila 0 al sur.
- Guardar por fold: score, RMSE por variable, configuración, semilla y número de horas. No comparar cambios a partir de un solo score agregado.

### 2. Fortalecer el baseline físico

- Tratar el prior físico y el `PerPixelAffineAnchor` como predictores base, no asumir que una red desde cero será mejor.
- Medir por separado el beneficio del relieve estático, gradientes/topografía, climatología horaria y ventanas de GFS.
- Entrenar `MultiScalePixelRidge` sobre residuos del anchor y mantenerlo si mejora consistentemente los folds futuros. Es una referencia rápida, ligera y difícil de sobreajustar frente a redes grandes.
- Aplicar solo límites físicos respaldados por la variable y revisar el impacto en la métrica antes de conservar cada postproceso.

### 3. Comparar modelos residuales de forma justa

Una vez fijados los folds, comparar en la misma validación:

- Las familias ya disponibles: `AndesCrossAttnUNet`, `AndesViTFNO` y `AndesConvGRU3D`.
- `LightGBM`, si las dependencias y el tiempo de GPU/CPU lo permiten.
- Cada modelo con la misma entrada, baseline y presupuesto comparable. Predecir residuos respecto al anchor; no asumir que una arquitectura más compleja mejora.
- Seleccionar épocas con la validación temporal y optimizar una pérdida alineada con el score oficial (`OfficialSkillLoss`). La penalización de gradiente puede ayudar al detalle espacial, pero ajustar su peso solo con validación y comprobar que no empeore el RMSE oficial.
- Usar semillas fijadas y guardar predicciones out-of-fold (OOF); toda predicción usada para entrenar el blender debe venir de un modelo que no vio ese bloque.

### 4. Ensamblar solo si OOF lo demuestra

- Comparar cada modelo individual con mezclas sencillas del anchor, Ridge y modelos que aporten errores complementarios.
- Empezar con pesos globales por variable. Probar bandas de elevación únicamente si la mejora se repite en los folds; más grados de libertad aumentan el riesgo de sobreajuste.
- Aprender los pesos en bloques temporales distintos de los usados para reportar el score final, o usar validación anidada. No optimizar pesos sobre predicciones in-sample.
- Preferir la mezcla más simple cuyo beneficio sea estable. Registrar los resultados por variable y fold, no solo el score escogido.

### 5. Reentrenar y generar la entrega

- Congelar arquitectura, features, postproceso, pesos de mezcla y política de semillas con las validaciones; después ajustar el modelo final con toda la data oficial de entrenamiento.
- Promediar semillas/modelos solo si OOF confirma menor error. No usar labels del test, datos externos ni leaderboard público para seleccionar hiperparámetros.
- Producir el CSV usando el orden de `sample_submission.csv`, conservando `id` y columnas `RH,T,U,V`; verificar número de filas, IDs únicos, ausencia de NaN/Inf y límites de RH.
- Ejecutar inferencia del checkpoint exportado y comprobar que reproduce el CSV generado. Guardar pesos y un notebook reproducible como exige el [`README.md`](./README.md).

## Criterios de aceptación para la implementación

- La validación no contiene entrenamiento posterior a cada periodo validado y aplica el embargo temporal documentado.
- La métrica local coincide con la definición y denominadores oficiales; se reportan score y RMSE de RH, T, U y V por fold.
- Se comparan climatología, baseline físico/Ridge y modelos candidatos con las mismas particiones.
- Cualquier mejora de ensemble/postproceso está demostrada en OOF temporal y no depende únicamente de un fold.
- El notebook corre de principio a fin con la data oficial y genera una submission reproducible que respeta el esquema y el orden del archivo de muestra.

## Recomendación inmediata

Implementar primero la validación de origen rodante y una tabla de resultados comparable. Luego ejecutar Stage 1 para medir los priors y Ridge; solo después correr Stage 2 y conservar las redes o el ensemble que mejoren consistentemente ese baseline. El pipeline actual ya contiene muchas de esas familias y pasos, pero su complejidad por sí sola no demuestra un score mejor: la calidad de la validación y los resultados OOF deben decidir.
