export function localFallbackAdvisor(question, lang, ctx) {
  const q = (question || "").toLowerCase();
  const place = ctx.place_name || "su zona";
  const elev = ctx.elevation_m ?? 3200;
  const crop = ctx.crop_name || "papa";
  const tmin = Number(ctx.min_temp_c ?? 2.0).toFixed(1);
  const tmax = Number(ctx.max_temp_c ?? 16.0).toFixed(1);
  const gfsMin = Number(ctx.gfs_min_temp_c ?? 6.0).toFixed(1);
  const tminHour = ctx.min_temp_hour || "05:00";
  const risk = ctx.frost_risk || "low";
  const maxWind = Math.round(Number(ctx.max_wind_kmh ?? 18));
  const maxRh = Math.round(Number(ctx.max_rh_pct ?? 80));
  const spray = ctx.spray_window || "06:00 - 10:00";
  const fungal = Boolean(ctx.fungal_risk);

  const isDiff = /(diferencia|27|gfs|comun|ia|modelo|why|better|imanir)/.test(q);
  const isSpray = /(fumig|abono|hampiy|viento|wayra|wind|spray|hora)/.test(q);
  const isFungal = /(rancha|hongo|humedad|unquy|huqu|fung|blight|lluvia)/.test(q);

  if (lang === "qu") {
    if (isDiff) {
      return `${place} (${elev} m) llaqtachaw qaway: hatun mapa (27 km) nin ${gfsMin} °C kanqa, ichanqa PachaQaway IA (3 km) hirkakunata rikar nin ${tmin} °C kanqa (${tminHour}). Tsaymi chakra qasa alerta mas chiqaq.`;
    }
    if (isSpray) {
      return `${place} chakrapaq: allin ura hampinapaq (fumigar) kaykan ${spray}. Mas sinchi wayra kanqa ${maxWind} km/h; sinchi wayrawanqa ama hampiychu.`;
    }
    if (isFungal) {
      return fungal
        ? `${place} chakrapaq: huqu (humedad) chayanqa ${maxRh}% kama. ${crop} chakraykichaw rancha unquy rikarinman. Tutapay raphikunata qaway.`
        : `${place} chakrapaq: huqu chayanqa ${maxRh}% kama. Kananqa manam hatun rancha unquy kantsu.`;
    }
    if (risk === "high") {
      return `QASA ALERTA ${place} (${elev} m): ${crop} chakrapaq chiri uranqa ${tmin} °C kama (${tminHour}). Manaraq 10:00 p. m. kaptin chakrata qarpay, q'usnita ruray hinaspa mallkikunata mantawan o ichuwan qatay.`;
    }
    if (risk === "medium") {
      return `PAQTATAQ ${place} (${elev} m): alalaq kanqa ${tmin} °C kama (${tminHour}), p'unchawpi ${tmax} °C. ${crop} llullu mallkikunata tuta qataykuy.`;
    }
    return `ALLINLLA ${place} (${elev} m): ${crop} chakrapaq manam sinchi qasa kantsu. Tuta mas chiri ${tmin} °C (${tminHour}), p'unchaw ${tmax} °C. Hampinapaq allin ura: ${spray}.`;
  }

  if (lang === "en") {
    if (isDiff) {
      return `In ${place} (${elev} m), standard 27 km global forecasts estimate a low of ${gfsMin} °C, while our 3 km Andean AI resolves local relief and predicts ${tmin} °C at ${tminHour}.`;
    }
    if (isSpray) {
      return `In ${place}, the best calm-wind window for spraying is ${spray}. Peak gusts reach ${maxWind} km/h; avoid spraying above 12 km/h.`;
    }
    if (isFungal) {
      return fungal
        ? `Humidity in ${place} reaches ${maxRh}%, raising late-blight risk for ${crop}. Inspect leaves early and avoid evening irrigation.`
        : `Peak humidity in ${place} is ${maxRh}%. Fungal disease risk for ${crop} stays low.`;
    }
    if (risk === "high") {
      return `FROST ALERT in ${place} (${elev} m) for ${crop}: low of ${tmin} °C around ${tminHour}. Before 10:00 PM, apply light soil irrigation, cover seedlings with straw or cloth, and prepare smoke barriers.`;
    }
    if (risk === "medium") {
      return `COLD CAUTION in ${place} (${elev} m): low of ${tmin} °C at ${tminHour} (high ${tmax} °C). Cover young ${crop} shoots overnight.`;
    }
    return `SAFE CONDITIONS in ${place} (${elev} m) for ${crop}: low ${tmin} °C (${tminHour}), high ${tmax} °C, peak wind ${maxWind} km/h. Best spraying window: ${spray}.`;
  }

  if (isDiff) {
    return `En ${place} (${elev} m), un pronóstico común (GFS 27 km) estima una mínima de ${gfsMin} °C porque promedia valles y nevados juntos. Nuestro modelo IA de 3 km ve el relieve real y predice ${tmin} °C cerca de ${tminHour}.`;
  }
  if (isSpray) {
    return `En ${place}, la mejor ventana para fumigar o abonar es ${spray}. Las ráfagas máximas llegarán a ${maxWind} km/h; evite fumigar si el viento pasa de 12 km/h.`;
  }
  if (isFungal) {
    return fungal
      ? `En ${place}, la humedad subirá hasta ${maxRh}%, aumentando el riesgo de rancha u hongos en ${crop}. Revise las hojas temprano y evite regar al anochecer.`
      : `En ${place}, la humedad máxima será de ${maxRh}%. Por ahora el riesgo de rancha u hongos en ${crop} es bajo.`;
  }
  if (risk === "high") {
    return `ALERTA DE HELADA en ${place} (${elev} m) para ${crop}: bajará hasta ${tmin} °C cerca de ${tminHour}. Antes de las 10:00 p. m.: aplique riego ligero al suelo, cubra almácigos con paja o mantas y prepare humo controlado.`;
  }
  if (risk === "medium") {
    return `PRECAUCIÓN POR FRÍO en ${place} (${elev} m): mínima de ${tmin} °C cerca de ${tminHour} (máxima ${tmax} °C). Proteja los brotes tiernos de ${crop} en las zonas bajas del valle.`;
  }
  return `SIN ALERTA DE HELADA en ${place} (${elev} m) para ${crop}: mínima de ${tmin} °C (${tminHour}), máxima de ${tmax} °C y viento máximo de ${maxWind} km/h. Mejor horario para fumigar: ${spray}.`;
}
