const MONTHS_SHORT_ES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "set", "oct", "nov", "dic"];
const MONTHS_FULL_ES = [
  "enero", "febrero", "marzo", "abril", "mayo", "junio",
  "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
];
const MONTHS_SHORT_EN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const MONTHS_FULL_EN = [
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December",
];

export function formatPeruHourShort(limaStr, lang = "es") {
  // Input: "YYYY-MM-DD HH:00"
  if (!limaStr || limaStr.length < 16) return limaStr || "";
  const [datePart, timePart] = limaStr.split(" ");
  const [, mmStr, ddStr] = datePart.split("-");
  const dd = parseInt(ddStr, 10);
  const mIdx = Math.max(0, Math.min(11, parseInt(mmStr, 10) - 1));
  const h = parseInt(timePart.slice(0, 2), 10);
  const ampm = h >= 12 ? "p. m." : "a. m.";
  const h12 = h % 12 === 0 ? 12 : h % 12;
  const mon = lang === "en" ? MONTHS_SHORT_EN[mIdx] : MONTHS_SHORT_ES[mIdx];
  return `${dd} ${mon} · ${h12}:00 ${ampm}`;
}

export function formatPeruHourSpoken(limaStr, lang = "es") {
  if (!limaStr || limaStr.length < 16) return limaStr || "";
  const [datePart, timePart] = limaStr.split(" ");
  const [, mmStr, ddStr] = datePart.split("-");
  const dd = parseInt(ddStr, 10);
  const mIdx = Math.max(0, Math.min(11, parseInt(mmStr, 10) - 1));
  const h = parseInt(timePart.slice(0, 2), 10);
  const h12 = h % 12 === 0 ? 12 : h % 12;
  if (lang === "en") {
    const ampm = h >= 12 ? "PM" : "AM";
    return `${MONTHS_FULL_EN[mIdx]} ${dd} at ${h12} ${ampm}`;
  }
  let period = "de la madrugada";
  if (h >= 6 && h < 12) period = "de la mañana";
  else if (h === 12) period = "del mediodía";
  else if (h > 12 && h < 19) period = "de la tarde";
  else if (h >= 19) period = "de la noche";
  return `${dd} de ${MONTHS_FULL_ES[mIdx]} a las ${h12} ${period}`;
}

export function formatHourOnly(limaStr) {
  if (!limaStr || limaStr.length < 16) return "";
  const h = parseInt(limaStr.slice(11, 13), 10);
  const ampm = h >= 12 ? "pm" : "am";
  const h12 = h % 12 === 0 ? 12 : h % 12;
  return `${h12}${ampm}`;
}

export function windSpeedKmh(uMs, vMs) {
  return Math.hypot(uMs, vMs) * 3.6;
}

export function windFromCompass(uMs, vMs) {
  // Meteorological FROM direction: wind blowing toward (u, v) comes from (-u, -v)
  const angleDeg = ((Math.atan2(-uMs, -vMs) * 180) / Math.PI + 360) % 360;
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  return dirs[Math.round(angleDeg / 45) % 8];
}

export function sampleGfsAtLatLon(scenario, grid, tIdx, lat, lon) {
  const gLats = grid.gfs_lats; // descending (north -> south)
  const gLons = grid.gfs_lons; // ascending (west -> east)
  const [gh, gw] = scenario.gfs_shape;

  let rBest = 0;
  let minDr = 1e9;
  for (let r = 0; r < gh; r++) {
    const d = Math.abs(gLats[r] - lat);
    if (d < minDr) {
      minDr = d;
      rBest = r;
    }
  }
  let cBest = 0;
  let minDc = 1e9;
  for (let c = 0; c < gw; c++) {
    const d = Math.abs(gLons[c] - lon);
    if (d < minDc) {
      minDc = d;
      cBest = c;
    }
  }
  const flat = rBest * gw + cBest;
  return {
    rh: scenario.gfs.rh[tIdx][flat],
    tempC: scenario.gfs.tc10[tIdx][flat] / 10,
    uMs: scenario.gfs.u10[tIdx][flat] / 10,
    vMs: scenario.gfs.v10[tIdx][flat] / 10,
  };
}

export function extractPixelSeries(scenario, grid, row, col) {
  const [, wrfW] = scenario.wrf_shape;
  const flat = row * wrfW + col;
  const lat = grid.wrf_lats[row];
  const lon = grid.wrf_lons[col];
  const elev = grid.dem_m[flat];
  const n = scenario.times_lima.length;

  const series = [];
  for (let t = 0; t < n; t++) {
    const rh = scenario.wrf.rh[t][flat];
    const tempC = scenario.wrf.tc10[t][flat] / 10;
    const uMs = scenario.wrf.u10[t][flat] / 10;
    const vMs = scenario.wrf.v10[t][flat] / 10;
    const windKmh = windSpeedKmh(uMs, vMs);
    const gfs = sampleGfsAtLatLon(scenario, grid, t, lat, lon);
    series.push({
      tIdx: t,
      lima: scenario.times_lima[t],
      utc: scenario.times_utc[t],
      rh,
      tempC,
      uMs,
      vMs,
      windKmh,
      windDir: windFromCompass(uMs, vMs),
      gfsTempC: gfs.tempC,
      gfsRh: gfs.rh,
      gfsWindKmh: windSpeedKmh(gfs.uMs, gfs.vMs),
    });
  }

  return { row, col, lat, lon, elevationM: elev, series };
}

export function summarizeAgroMetrics(pixelData, cropRules) {
  const { series } = pixelData;
  let minPoint = series[0];
  let maxPoint = series[0];
  let maxWindPoint = series[0];
  let maxRh = 0;
  let frostHours = 0;
  let highRhHours = 0;

  for (const pt of series) {
    if (pt.tempC < minPoint.tempC) minPoint = pt;
    if (pt.tempC > maxPoint.tempC) maxPoint = pt;
    if (pt.windKmh > maxWindPoint.windKmh) maxWindPoint = pt;
    if (pt.rh > maxRh) maxRh = pt.rh;
    if (pt.tempC <= cropRules.frost_c) frostHours += 1;
    if (pt.rh >= cropRules.fungal_rh) highRhHours += 1;
  }

  const gfsMinTempC = Math.min(...series.map((p) => p.gfsTempC));

  let frostRisk = "low";
  if (minPoint.tempC <= cropRules.frost_c) {
    frostRisk = "high";
  } else if (minPoint.tempC <= cropRules.caution_c) {
    frostRisk = "medium";
  }

  // Find longest daytime low-wind spraying window (06:00 - 17:00 Peru time, wind <= max_spray_kmh)
  let bestRun = [];
  let curRun = [];
  for (const pt of series) {
    const hh = parseInt(pt.lima.slice(11, 13), 10);
    const isDay = hh >= 6 && hh <= 17;
    if (isDay && pt.windKmh <= cropRules.max_spray_kmh) {
      curRun.push(pt);
      if (curRun.length > bestRun.length) bestRun = curRun;
    } else {
      curRun = [];
    }
  }

  const sprayWindow =
    bestRun.length >= 2
      ? `${formatPeruHourShort(bestRun[0].lima)} - ${formatHourOnly(bestRun[bestRun.length - 1].lima)}`
      : null;

  return {
    minTempC: minPoint.tempC,
    minTempLima: minPoint.lima,
    minTempHour: formatPeruHourShort(minPoint.lima),
    maxTempC: maxPoint.tempC,
    maxTempLima: maxPoint.lima,
    maxTempHour: formatPeruHourShort(maxPoint.lima),
    gfsMinTempC,
    tempDiffVsGfs: minPoint.tempC - gfsMinTempC,
    gfsMissedFrost: frostRisk === "high" && gfsMinTempC > cropRules.caution_c,
    maxWindKmh: maxWindPoint.windKmh,
    maxWindDir: maxWindPoint.windDir,
    maxRh,
    frostRisk,
    frostHours,
    fungalRisk: highRhHours >= 4 || maxRh >= cropRules.fungal_rh + 5,
    sprayWindow,
    sprayStartLima: bestRun.length >= 2 ? bestRun[0].lima : null,
    sprayEndLima: bestRun.length >= 2 ? bestRun[bestRun.length - 1].lima : null,
  };
}

export function tempToColorRgba(tempC) {
  // Perceptually clear Andean temperature ramp: -10 C (violet/blue) -> 0 C (cyan) -> 12 C (green/yellow) -> 24 C (red)
  const stops = [
    [-10, [49, 46, 129]],
    [-2, [37, 99, 235]],
    [0, [6, 182, 212]],
    [6, [34, 197, 94]],
    [13, [234, 179, 8]],
    [19, [249, 115, 22]],
    [26, [220, 38, 38]],
  ];
  return interpolateRamp(tempC, stops, 195);
}

export function rhToColorRgba(rh) {
  const stops = [
    [15, [217, 119, 6]],
    [45, [250, 204, 21]],
    [70, [56, 189, 248]],
    [95, [29, 78, 216]],
  ];
  return interpolateRamp(rh, stops, 190);
}

export function windToColorRgba(kmh) {
  const stops = [
    [0, [34, 197, 94]],
    [12, [234, 179, 8]],
    [24, [249, 115, 22]],
    [38, [185, 28, 28]],
  ];
  return interpolateRamp(kmh, stops, 190);
}

function interpolateRamp(val, stops, alpha) {
  if (val <= stops[0][0]) return [...stops[0][1], alpha];
  const last = stops[stops.length - 1];
  if (val >= last[0]) return [...last[1], alpha];
  for (let i = 0; i < stops.length - 1; i++) {
    const [v0, c0] = stops[i];
    const [v1, c1] = stops[i + 1];
    if (val >= v0 && val <= v1) {
      const t = (val - v0) / (v1 - v0);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * t),
        Math.round(c0[1] + (c1[1] - c0[1]) * t),
        Math.round(c0[2] + (c1[2] - c0[2]) * t),
        alpha,
      ];
    }
  }
  return [128, 128, 128, alpha];
}

export function formatTempSpoken(tempC, lang = "es") {
  const val = Number(tempC);
  const absStr = Math.abs(val).toFixed(1).replace(".", lang === "en" ? "." : " coma ");
  if (val < 0) {
    return lang === "en" ? `minus ${absStr} degrees Celsius` : `menos ${absStr} grados`;
  }
  return lang === "en" ? `${absStr} degrees Celsius` : `${absStr} grados`;
}

export function speakSummary(text, lang, onEnd) {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) {
    if (onEnd) onEnd();
    return false;
  }
  window.speechSynthesis.cancel();
  // Normalize negative numbers and units so TTS never reads '-' as 'guion'
  let clean = String(text || "");
  if (lang === "en") {
    clean = clean
      .replace(/(^|[\s(:])[-−](\d+(?:\.\d+)?)/g, "$1minus $2")
      .replace(/°C|\bC\b/g, "degrees Celsius")
      .replace(/km\/h/g, "kilometers per hour");
  } else {
    clean = clean
      .replace(/(^|[\s(:])[-−](\d+(?:\.\d+)?)/g, "$1menos $2")
      .replace(/°C/g, "grados")
      .replace(/km\/h/g, "kilómetros por hora");
  }
  const utter = new SpeechSynthesisUtterance(clean);
  utter.lang = lang === "en" ? "en-US" : "es-PE";
  utter.rate = 0.92;
  utter.onend = () => onEnd && onEnd();
  utter.onerror = () => onEnd && onEnd();
  window.speechSynthesis.speak(utter);
  return true;
}
