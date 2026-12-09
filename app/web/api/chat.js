export default async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");

  if (req.method === "OPTIONS") {
    return res.status(204).end();
  }
  if (req.method !== "POST") {
    return res.status(405).json({ error: "Method not allowed" });
  }

  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  const question = String(body.question || "").trim();
  const lang = ["es", "qu", "en"].includes(body.lang) ? body.lang : "es";
  const context = body.context || {};

  const apiKey = (process.env.GEMINI_API_KEY || "").trim();
  if (apiKey && question) {
    try {
      const langGuide = {
        es: "Espanol claro y sencillo para agricultores rurales mayores de 30 anos en Ancash, Peru.",
        qu: "Quechua Ancashino (variedad Huaylas / Ancash, natural y respetuoso) con aclaracion breve entre parentesis para numeros o acciones tecnicas.",
        en: "Clear, practical English for Andean farmers and mountain visitors.",
      }[lang];

      const prompt = [
        "Eres PachaQaway, asistente agricola practico de la Cordillera Blanca (Ancash, Peru).",
        "Responde SIEMPRE usando unicamente los datos numericos reales del modelo IA 3 km en el contexto.",
        "Usa frases cortas, claras y accionables. No uses emojis ni jerga de IA.",
        `Idioma obligatorio: ${langGuide}`,
        `Contexto real (modelo IA 3 km): ${JSON.stringify(context)}`,
        `Pregunta: ${question}`,
      ].join("\n");

      const url = `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key=${encodeURIComponent(apiKey)}`;
      const upstream = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          contents: [{ parts: [{ text: prompt }] }],
          generationConfig: { temperature: 0.3, maxOutputTokens: 320 },
        }),
      });
      if (upstream.ok) {
        const data = await upstream.json();
        const parts = data?.candidates?.[0]?.content?.parts || [];
        const reply = parts.map((p) => p.text || "").join("").trim();
        if (reply) {
          return res.status(200).json({ reply, engine: "gemini" });
        }
      }
    } catch (_) {
      // Fall back cleanly to grounded deterministic advisor below
    }
  }

  return res.status(200).json({
    reply: buildLocalReply(question, lang, context),
    engine: "local_agro",
  });
}

function buildLocalReply(question, lang, ctx) {
  const q = question.toLowerCase();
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
      return `${place} (${elev} m) llaqtachaw qaway: hatun mapa (27 km) nin ${gfsMin} C kanqa, ichanqa PachaQaway IA (3 km) hirkakunata rikar nin ${tmin} C kanqa (${tminHour}). Tsaymi chakra qasa alerta mas chiqaq.`;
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
      return `QASA ALERTA ${place} (${elev} m) llaqtachaw: ${crop} chakrapaq chiri uranqa ${tmin} C kama (${tminHour}). Ruranayki: manaraq 10:00 p. m. kaptin chakrata qarpay, q'usnita ruray hinaspa mallkikunata mantawan o ichuwan qatay.`;
    }
    if (risk === "medium") {
      return `PAQTATAQ ${place} (${elev} m): alalaq kanqa ${tmin} C kama (${tminHour}), p'unchawpi ${tmax} C. ${crop} llullu mallkikunata tuta qataykuy.`;
    }
    return `ALLINLLA ${place} (${elev} m): ${crop} chakrapaq manam sinchi qasa kantsu. Tuta mas chiri ${tmin} C (${tminHour}), p'unchaw ${tmax} C. Hampinapaq allin ura: ${spray}.`;
  }

  if (lang === "en") {
    if (isDiff) {
      return `In ${place} (${elev} m), standard 27 km global forecasts estimate a low of ${gfsMin} C, whereas our 3 km Andean AI model resolves local valleys and predicts ${tmin} C at ${tminHour}.`;
    }
    if (isSpray) {
      return `In ${place}, the best low-wind window for spraying is ${spray}. Peak gusts reach ${maxWind} km/h; avoid spraying above 12 km/h.`;
    }
    if (isFungal) {
      return fungal
        ? `Humidity in ${place} reaches ${maxRh}%, raising late-blight (fungal) risk for ${crop}. Inspect leaves early and avoid evening irrigation.`
        : `Peak humidity in ${place} is ${maxRh}%. Fungal disease risk for ${crop} remains low over the next 48 hours.`;
    }
    if (risk === "high") {
      return `FROST ALERT in ${place} (${elev} m) for ${crop}: temperature drops to ${tmin} C around ${tminHour}. Before 10:00 PM: apply light soil watering, cover seedlings with straw or blankets, and prepare controlled smoke barriers.`;
    }
    if (risk === "medium") {
      return `COLD CAUTION in ${place} (${elev} m): low of ${tmin} C at ${tminHour} (high ${tmax} C). Cover young ${crop} plots overnight.`;
    }
    return `SAFE CONDITIONS in ${place} (${elev} m) for ${crop}: low ${tmin} C (${tminHour}), high ${tmax} C, peak wind ${maxWind} km/h. Best spraying window: ${spray}.`;
  }

  if (isDiff) {
    return `En ${place} (${elev} m), una app comun de clima (GFS 27 km) estima una minima de ${gfsMin} C porque promedia valles y nevados en un solo cuadro. Nuestro modelo IA de 3 km ve el relieve real y predice ${tmin} C a las ${tminHour}.`;
  }
  if (isSpray) {
    return `En ${place}, la mejor ventana para fumigar o aplicar abono foliar es ${spray}. Las rafagas maximas llegaran a ${maxWind} km/h; evite fumigar si el viento pasa de 12 km/h.`;
  }
  if (isFungal) {
    return fungal
      ? `En ${place}, la humedad subira hasta ${maxRh}%, elevando el riesgo de rancha u hongos en ${crop}. Revise las hojas temprano y evite regar al anochecer.`
      : `En ${place}, la humedad maxima sera de ${maxRh}%. Por ahora el riesgo de rancha u hongos en ${crop} se mantiene bajo.`;
  }
  if (risk === "high") {
    return `ALERTA DE HELADA en ${place} (${elev} m) para ${crop}: la temperatura bajara hasta ${tmin} C cerca de las ${tminHour}. Que hacer antes de las 10:00 p. m.: aplicar riego ligero al suelo, cubrir almacigos con paja o mantas y preparar humo controlado en bordes de la chacra.`;
  }
  if (risk === "medium") {
    return `PRECAUCION POR FRIO en ${place} (${elev} m): la minima llegara a ${tmin} C a las ${tminHour} (maxima ${tmax} C). Proteja brotes tiernos de ${crop} en las partes bajas donde se empoza el aire frio.`;
  }
  return `SIN ALERTA DE HELADA en ${place} (${elev} m) para ${crop}: minima de ${tmin} C (${tminHour}), maxima de ${tmax} C y viento maximo de ${maxWind} km/h. Mejor horario para fumigar: ${spray}.`;
}
