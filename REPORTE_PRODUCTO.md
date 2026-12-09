# Reporte del producto · PachaQaway

**Integrantes:** [Nombre 1], [Nombre 2], [Nombre 3], [Nombre 4]
**Producto:** [LINK DE LA DEMO] · también se ejecuta en local con `python run.py` (ver README)
**Video pitch:** [LINK DEL VIDEO]

---

## 1. ¿Qué modelo o arquitectura usaron?

Un **modelo mixto de dos expertos**: una parte para temperatura y humedad (RH, T) y otra para el viento (U, V). Combina cinco componentes y mezcla sus salidas con pesos distintos para cada variable:

1. **Base física:** interpolación del GFS con el gradiente de −3.45 K/km medido en los datos, más una climatología horaria de los residuos. Respeta el reinicio diario de WRF a las 00 UTC.
2. **PixelRidge:** una regresión ridge por píxel sobre componentes principales de varios instantes del GFS y de sus estadísticas de 24 h, con base horaria y características de Fourier aleatorias. Predice lo que la base física no explica.
3. **Tres familias neuronales**, cada una entrenada con 3 semillas: `convgru_unet` (ConvGRU bidireccional, atención cruzada y U-Net), `fullres_dilated` (resolución nativa 70×35 con convoluciones dilatadas) y `convnext_vit` (ConvNeXt y ViT).

**Entradas:** 11 instantes del GFS entre −12 h y +12 h, 32 canales derivados del GFS (punto de rocío, déficit de presión de vapor, divergencia, vorticidad, tendencias y amplitud diurna) y 22 canales del relieve (gradientes, diferencia de altitud con el GFS, abrigo y bloqueo del viento en 8 direcciones, etc.). **Pérdida:** alineada con la métrica oficial (error normalizado por el RMSE de la climatología), más términos físicos (consistencia del punto de rocío y del gradiente de T para el experto termodinámico; magnitud de la velocidad, divergencia y vorticidad para el de viento). **Validación:** causal, de origen rodante, con 3 bloques de mayo–junio y purga de 24 h entre entrenamiento y validación; el modelo final se reentrena con el 100 % del entrenamiento.

| | |
|---|---|
| Arquitectura | Base física + PixelRidge + 3 familias neuronales × 3 semillas, con experto termodinámico y de viento; mezcla por variable |
| Parámetros / tamaño de los pesos | ~37.5 M parámetros en las redes; `models/modelo.pt` pesa 91.5 MB |
| Score en el leaderboard público | [COMPLETAR con el score de la submission final] (la versión 1 del equipo llegó a 0.48974) |
| Score en tu validación local | 0.4906 (validación causal anidada, guardada en el checkpoint) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | 9.15 s para generar el pronóstico de 48 h en GPU (medido al crear el snapshot); en CPU: [COMPLETAR midiendo con `python run.py --device cpu`] |

## 2. ¿Para quién es y qué problema le resuelve?

Para el **agricultor y el ganadero de la Cordillera Blanca** (papa, maíz, quinua, ganado), en comunidades como Huaraz, Carhuaz, Chavín, Recuay o Catac. Secundariamente, para guías de montaña (Laguna 69, Huascarán) y para municipalidades que deben priorizar zonas.

Hoy decide si proteger sus cultivos con un pronóstico que le da **un solo número para 27 km**, el mismo para el valle y la puna. Con PachaQaway sabe, para su comunidad o para el punto exacto que toque en el mapa, si bajará de la temperatura crítica **de su cultivo**, a qué hora y por cuánto tiempo, y decide si cubrir los almácigos, regar ligeramente o fumigar en la ventana de poco viento. El asistente le responde en español, quechua o inglés, y puede leerle el resumen en voz alta.

## 3. ¿Cuál es la propuesta de valor del producto?

Convierte el pronóstico gratuito de siempre en una **decisión para tu chacra**: una alerta a 3 km, con umbral por cultivo, hora de la mínima, qué hacer y cuándo fumigar, en tu idioma y desde el celular. El valor está en que el relieve cambia la respuesta: en el caso de la helada del 24 de junio de 2024, la mínima del modelo difiere de la del GFS interpolado entre **−7.0 °C y +6.6 °C** según la comunidad (media de 2.1 °C), y esa diferencia puede decidir si el agricultor protege o no sus cultivos. [OPCIONAL: añadir una frase con el impacto esperado si tienen un dato verificable, por ejemplo, cultivos protegidos o pérdidas evitadas.]

> Nota para quien lea el reporte: esa comparación es entre la salida del modelo y el GFS, no contra una medición en campo. Está calculada sobre el caso histórico incluido en la app.

## 4. ¿Por qué tu producto es diferente a algo usual?

- **Ve el relieve.** Una app de clima común interpola el GFS. En el caso del 24 de junio de 2024, el GFS daba +1.5 °C de mínima en el Huascarán frente a −5.5 °C del modelo, y −2.1 °C en Chacas frente a +4.5 °C del modelo: el GFS se queda corto en las alturas y alarma de más en algunos valles.
- **Habla el idioma del usuario.** Está en español, **quechua ancashino** e inglés, con letra grande y lectura en voz alta.
- **Responde a la pregunta del agricultor, no a la del meteorólogo.** El riesgo depende del cultivo (por ejemplo, la papa se considera en riesgo a 0 °C y el maíz a 2 °C), e incluye la ventana de fumigación y el riesgo de rancha.
- **Permite comparar.** Con un botón se alterna entre la IA de 3 km y el GFS original en el mapa, y se puede tocar cualquier punto, no solo las 18 comunidades.
- **Es robusto.** Si falla la descarga del pronóstico en vivo, la app muestra el último guardado, y el asistente tiene un motor local si falla el modelo de lenguaje.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **GFS:** `gfs_forecast.py` descarga de Open-Meteo el pronóstico de las próximas 48 horas (con una ventana de 12 horas de margen), con caché de 2 h para respetar el límite del plan gratuito.
2. **Modelo:** `downscaler.py` carga `models/modelo.pt` y produce mapas de 3 km (70×35) de RH, T, U y V.
3. **Motor agroclimático (`agro_engine.py`):** ubica las 18 comunidades en la grilla, aplica los umbrales de cada cultivo, calcula la mínima, las horas bajo el umbral, la ventana de fumigación (viento bajo durante el día) y el riesgo de hongos por humedad. Guarda todo en un JSON compacto.
4. **Interfaz (React + Leaflet):** muestra la alerta principal, el mapa con capas (temperatura, helada, humedad, viento), los gráficos de 48 horas, las tarjetas de acción y el asistente.
5. **Asistente:** recibe la pregunta del usuario junto con los números reales del pronóstico. Con una clave de Gemini configurada, redacta la respuesta en el idioma elegido; sin ella, usa reglas locales que responden con esos mismos números. Para que el asistente no invente cifras, se le indica que use solo los datos del contexto.

## 6. Limitaciones y próximos pasos

- **Resolución.** Cada píxel mide ~3 km y usa la altitud promedio de la celda, no la de la parcela. En una ladera o una quebrada pequeña la temperatura real puede ser distinta.
- **Es un pronóstico del pronóstico.** El modelo imita a WRF y hereda sus errores y los del GFS. Entrenó con datos de febrero a junio de 2024; su desempeño en otras épocas del año (por ejemplo, la temporada de lluvias) es menos conocido. Los umbrales por cultivo son una aproximación fijada por el equipo en `agro_engine.py` y conviene validarlos con técnicos agrarios.
- **Viento y humedad** son las variables más difíciles de predecir; las alertas de helada son más confiables que las de fumigación.
- **Despliegue.** La versión en Vercel muestra el último pronóstico guardado, no el de este instante; el pronóstico en vivo necesita ejecutar el servidor local.
- **Quechua.** Los textos en quechua deben ser revisados por hablantes nativos antes de un uso masivo.
- **Próximos pasos:** validar con estaciones meteorológicas reales (por ejemplo, las del proyecto AIRE-ANDINO), enviar las alertas por WhatsApp o SMS (llegan donde no hay datos móviles estables), añadir más cultivos y umbrales por etapa de crecimiento, un servidor en la nube para el pronóstico en vivo y un modo con voz completa en quechua.
