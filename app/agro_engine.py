"""
Agricultural domain intelligence for Cordillera Blanca (Ancash, Peru).

Maps real Ancash farming communities onto the 3 km WRF grid, computes crop-specific
frost/spray/disease/wind advisories, and provides a grounded multilingual
Spanish / Quechua Ancashino / English advisor backed by real 3 km model outputs.
"""
from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


COMMUNITIES: List[Dict[str, Any]] = [
    {"id": "huaraz", "name": "Huaraz", "zone": "Callejon de Huaylas", "lat": -9.5278, "lon": -77.5278, "profile": "agricultura"},
    {"id": "carhuaz", "name": "Carhuaz", "zone": "Callejon de Huaylas", "lat": -9.2819, "lon": -77.6447, "profile": "agricultura"},
    {"id": "marcara_vicos", "name": "Marcara / Vicos", "zone": "Comunidad Campesina", "lat": -9.3228, "lon": -77.6064, "profile": "agricultura"},
    {"id": "yungay", "name": "Yungay", "zone": "Callejon de Huaylas", "lat": -9.1394, "lon": -77.7450, "profile": "agricultura"},
    {"id": "mancos", "name": "Mancos", "zone": "Base Huascaran", "lat": -9.1886, "lon": -77.6908, "profile": "agricultura"},
    {"id": "caraz", "name": "Caraz", "zone": "Huaylas", "lat": -9.0467, "lon": -77.8108, "profile": "agricultura"},
    {"id": "recuay", "name": "Recuay", "zone": "Cabecera de Valle", "lat": -9.7219, "lon": -77.4561, "profile": "ganaderia"},
    {"id": "catac", "name": "Catac", "zone": "Puna / Ganaderia", "lat": -9.8056, "lon": -77.4314, "profile": "ganaderia"},
    {"id": "olleros", "name": "Olleros", "zone": "Valle Alto", "lat": -9.6697, "lon": -77.4667, "profile": "ganaderia"},
    {"id": "chavin", "name": "Chavin de Huantar", "zone": "Conchucos", "lat": -9.5861, "lon": -77.1772, "profile": "agricultura"},
    {"id": "san_marcos", "name": "San Marcos", "zone": "Conchucos", "lat": -9.5236, "lon": -77.1597, "profile": "agricultura"},
    {"id": "huari", "name": "Huari", "zone": "Conchucos", "lat": -9.3481, "lon": -77.1722, "profile": "agricultura"},
    {"id": "chacas", "name": "Chacas", "zone": "Asuncion / Conchucos", "lat": -9.1603, "lon": -77.3653, "profile": "agricultura"},
    {"id": "yanama", "name": "Yanama", "zone": "Zona Alta", "lat": -9.0000, "lon": -77.3267, "profile": "agricultura"},
    {"id": "pariacoto", "name": "Pariacoto", "zone": "Valle Calido / Frutales", "lat": -9.5556, "lon": -77.8825, "profile": "frutales"},
    {"id": "chiquian", "name": "Chiquian", "zone": "Bolognesi", "lat": -10.1511, "lon": -77.1561, "profile": "ganaderia"},
    {"id": "laguna69", "name": "Laguna 69 / Cebollapampa", "zone": "Alta Montana", "lat": -9.0117, "lon": -77.6108, "profile": "montana"},
    {"id": "huascaran", "name": "Nevado Huascaran", "zone": "Alta Montana", "lat": -9.1222, "lon": -77.6042, "profile": "montana"},
]

CROPS: Dict[str, Dict[str, Any]] = {
    "papa": {"frost_c": 0.0, "caution_c": 2.5, "max_spray_kmh": 12.0, "fungal_rh": 85.0},
    "maiz": {"frost_c": 2.0, "caution_c": 4.5, "max_spray_kmh": 12.0, "fungal_rh": 82.0},
    "quinua": {"frost_c": -2.0, "caution_c": 1.0, "max_spray_kmh": 15.0, "fungal_rh": 88.0},
    "ganado": {"frost_c": -1.0, "caution_c": 2.0, "max_spray_kmh": 25.0, "fungal_rh": 92.0},
}


def utc_str_to_lima_iso(t_utc: str) -> str:
    dt = datetime.strptime(str(t_utc), "%Y%m%d%H") - timedelta(hours=5)
    return dt.strftime("%Y-%m-%d %H:00")


def map_communities_to_grid(static: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    lats = np.asarray(static["wrf_lats"], dtype=np.float64)
    lons = np.asarray(static["wrf_lons"], dtype=np.float64)
    dem = np.asarray(static["dem"], dtype=np.float32)

    mapped: List[Dict[str, Any]] = []
    for item in COMMUNITIES:
        r = int(np.argmin(np.abs(lats - item["lat"])))
        c = int(np.argmin(np.abs(lons - item["lon"])))
        mapped.append(
            {
                **item,
                "row": r,
                "col": c,
                "grid_lat": round(float(lats[r]), 4),
                "grid_lon": round(float(lons[c]), 4),
                "elevation_m": int(round(float(dem[r, c]))),
            }
        )
    return mapped


def build_compact_scenario(
    scenario_id: str,
    label_es: str,
    label_qu: str,
    label_en: str,
    source_note: str,
    Y_wrf: np.ndarray,
    X_gfs: np.ndarray,
    times_utc: np.ndarray,
    static: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """
    Pack 3 km WRF-like predictions (H, 70, 35, 4) and 27 km GFS inputs (H, 17, 13, 4)
    into compact scaled integer arrays for fast smartphone loading.

    Scaling conventions:
      rh_x1   : uint8-like int [0..100] (%)
      tc_x10  : int (Celsius * 10)
      u_x10   : int (m/s * 10)
      v_x10   : int (m/s * 10)
    """
    Y_f = np.asarray(Y_wrf, dtype=np.float32)
    X_f = np.asarray(X_gfs, dtype=np.float32)
    times_list = [str(t) for t in times_utc]
    lima_times = [utc_str_to_lima_iso(t) for t in times_list]

    wrf_rh = np.rint(np.clip(Y_f[..., 0], 0.0, 100.0)).astype(np.int16)
    wrf_tc10 = np.rint((Y_f[..., 1] - 273.15) * 10.0).astype(np.int16)
    wrf_u10 = np.rint(Y_f[..., 2] * 10.0).astype(np.int16)
    wrf_v10 = np.rint(Y_f[..., 3] * 10.0).astype(np.int16)

    gfs_rh = np.rint(np.clip(X_f[..., 0], 0.0, 100.0)).astype(np.int16)
    gfs_tc10 = np.rint((X_f[..., 1] - 273.15) * 10.0).astype(np.int16)
    gfs_u10 = np.rint(X_f[..., 2] * 10.0).astype(np.int16)
    gfs_v10 = np.rint(X_f[..., 3] * 10.0).astype(np.int16)

    # Flatten each timestep (70*35 = 2450) for much smaller JSON overhead
    h_count = Y_f.shape[0]
    return {
        "id": scenario_id,
        "label": {"es": label_es, "qu": label_qu, "en": label_en},
        "source_note": source_note,
        "times_utc": times_list,
        "times_lima": lima_times,
        "wrf_shape": [int(Y_f.shape[1]), int(Y_f.shape[2])],
        "gfs_shape": [int(X_f.shape[1]), int(X_f.shape[2])],
        "wrf": {
            "rh": wrf_rh.reshape(h_count, -1).tolist(),
            "tc10": wrf_tc10.reshape(h_count, -1).tolist(),
            "u10": wrf_u10.reshape(h_count, -1).tolist(),
            "v10": wrf_v10.reshape(h_count, -1).tolist(),
        },
        "gfs": {
            "rh": gfs_rh.reshape(h_count, -1).tolist(),
            "tc10": gfs_tc10.reshape(h_count, -1).tolist(),
            "u10": gfs_u10.reshape(h_count, -1).tolist(),
            "v10": gfs_v10.reshape(h_count, -1).tolist(),
        },
    }


def build_full_payload(
    scenarios: Dict[str, Dict[str, Any]],
    static: Dict[str, np.ndarray],
    model_meta: Dict[str, Any],
) -> Dict[str, Any]:
    dem_int = np.rint(static["dem"]).astype(np.int16)
    return {
        "generated_at_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_meta": model_meta,
        "grid": {
            "wrf_lats": [round(float(v), 4) for v in static["wrf_lats"]],
            "wrf_lons": [round(float(v), 4) for v in static["wrf_lons"]],
            "gfs_lats": [round(float(v), 4) for v in static["gfs_lats"]],
            "gfs_lons": [round(float(v), 4) for v in static["gfs_lons"]],
            "dem_m": dem_int.reshape(-1).tolist(),
        },
        "communities": map_communities_to_grid(static),
        "crops": CROPS,
        "scenarios": scenarios,
    }


def answer_chat_question(
    question: str,
    lang: str,
    context: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Answer farmer questions grounded strictly in the active 3 km model forecast.
    Uses Gemini API when GEMINI_API_KEY env var is configured; falls back cleanly
    to a deterministic ES / Quechua Ancashino / EN agricultural advisor.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        llm_reply = _call_gemini_grounded(api_key, question, lang, context)
        if llm_reply:
            return {"reply": llm_reply, "engine": "gemini"}
    return {"reply": _deterministic_advisor(question, lang, context), "engine": "local_agro"}


def _call_gemini_grounded(
    api_key: str,
    question: str,
    lang: str,
    context: Dict[str, Any],
) -> Optional[str]:
    lang_names = {
        "es": "Espanol claro y sencillo para agricultores rurales mayores de 30 anos en Ancash, Peru.",
        "qu": "Quechua Ancashino (variedad Huaylas / Ancash, natural y respetuoso) con aclaracion breve entre parentesis si hay una unidad numerica.",
        "en": "Clear, simple, practical English for Andean farmers and mountain visitors.",
    }
    target_lang = lang_names.get(lang, lang_names["es"])
    system_prompt = (
        "Eres PachaQaway, un asistente agricola practico de la Cordillera Blanca (Ancash, Peru). "
        "Responde SIEMPRE usando unicamente los datos numericos reales del modelo de 3 km proporcionados en el contexto. "
        "Habla con frases cortas, calidas, claras y accionables (sin tecnicismos de IA ni emojis). "
        f"Idioma obligatorio de respuesta: {target_lang}\n\n"
        f"Contexto del pronostico actual (modelo IA 3 km):\n{json.dumps(context, ensure_ascii=False)}"
    )
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.0-flash:generateContent?key={api_key}"
    )
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": f"{system_prompt}\n\nPregunta del usuario: {question}"}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 320},
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts).strip()
        return text or None
    except Exception:
        return None


def _deterministic_advisor(question: str, lang: str, ctx: Dict[str, Any]) -> str:
    q = (question or "").lower()
    place = ctx.get("place_name", "su zona")
    elev = ctx.get("elevation_m", 3200)
    crop = ctx.get("crop_name", "papa")
    tmin = ctx.get("min_temp_c", 2.0)
    tmin_hour = ctx.get("min_temp_hour", "05:00")
    tmax = ctx.get("max_temp_c", 16.0)
    gfs_tmin = ctx.get("gfs_min_temp_c", 6.0)
    risk = ctx.get("frost_risk", "low")
    max_wind = ctx.get("max_wind_kmh", 18.0)
    max_rh = ctx.get("max_rh_pct", 80.0)
    spray_window = ctx.get("spray_window", "06:00 - 10:00")
    fungal = ctx.get("fungal_risk", False)

    is_frost = any(w in q for w in ("helada", "frio", "qasa", "alalaq", "frost", "cold", "proteg", "tsapay", "cuidar", "hielo"))
    is_spray = any(w in q for w in ("fumig", "abono", "hampiy", "viento", "wayra", "wind", "spray", "hora"))
    is_fungal = any(w in q for w in ("rancha", "hongo", "humedad", "unquy", "huqu", "fung", "blight", "lluvia"))
    is_diff = any(w in q for w in ("diferencia", "27", "gfs", "comun", "ia", "modelo", "why", "better", "imanir"))

    if lang == "qu":
        if is_diff:
            return (
                f"{place} ({elev} m) llaqtachaw qaway: hatun mapa (27 km) nin {gfs_tmin:.1f} C kanqa, "
                f"ichanqa PachaQaway IA (3 km) hirkakunata rikar nin {tmin:.1f} C kanqa ({tmin_hour}). "
                "Tsaymi chakra qasa alerta mas chiqaq."
            )
        if is_spray:
            return (
                f"{place} chakrapaq: allin ura hampinapaq (fumigar) kaykan {spray_window}. "
                f"Mas sinchi wayra kanqa {max_wind:.0f} km/h; sinchi wayrawanqa ama hampiychu."
            )
        if is_fungal:
            if fungal:
                return (
                    f"{place} chakrapaq: huqu (humedad) chayanqa {max_rh:.0f}% kama. "
                    f"{crop} chakraykichaw rancha unquy rikarinman. Paqaspa qipanta raphikunata qaway."
                )
            return (
                f"{place} chakrapaq: huqu chayanqa {max_rh:.0f}% kama. "
                "Kananqa manam hatun rancha unquy kantsu, ichanqa chakraykita qawaykuy."
            )
        if is_frost or True:
            if risk == "high":
                return (
                    f"QASA ALERTA {place} ({elev} m) llaqtachaw: {crop} chakrapaq chiri uranqa {tmin:.1f} C kama "
                    f"({tmin_hour}). Ruranayki: tuta manaraq 10:00 p. m. kaptin chakrata qarpay, q'usnita ruray "
                    "hinaspa mallkikunata mantawan o ichuwan qatay."
                )
            if risk == "medium":
                return (
                    f"PAQTATAQ {place} ({elev} m): alalaq kanqa {tmin:.1f} C kama ({tmin_hour}), "
                    f"p'unchawpi {tmax:.1f} C. {crop} llullu mallkikunata qataykuy tuta."
                )
            return (
                f"ALLINLLA {place} ({elev} m): {crop} chakrapaq manam sinchi qasa kantsu. "
                f"Tuta mas chiri {tmin:.1f} C ({tmin_hour}), p'unchaw {tmax:.1f} C. "
                f"Hampinapaq allin ura: {spray_window}."
            )

    if lang == "en":
        if is_diff:
            return (
                f"For {place} ({elev} m), standard global weather forecasts (27 km) estimate a minimum of {gfs_tmin:.1f} C, "
                f"while our 3 km Andean AI model accounts for local valley elevation and predicts {tmin:.1f} C at {tmin_hour}."
            )
        if is_spray:
            return (
                f"In {place}, the best low-wind window for spraying or foliar fertilizer is {spray_window}. "
                f"Peak wind gusts reach {max_wind:.0f} km/h; avoid spraying during afternoon gusts."
            )
        if is_fungal:
            if fungal:
                return (
                    f"Humidity in {place} reaches {max_rh:.0f}%, creating late-blight (fungal) risk for {crop}. "
                    "Inspect leaves in the morning and avoid evening overhead irrigation."
                )
            return (
                f"Maximum humidity in {place} is {max_rh:.0f}%. Fungal disease risk for {crop} stays low over the next 48 hours."
            )
        if risk == "high":
            return (
                f"FROST ALERT in {place} ({elev} m) for {crop}: temperature drops to {tmin:.1f} C around {tmin_hour}. "
                "Recommended actions before 10:00 PM: light preventive irrigation, cover seedlings with straw or cloth, and prepare controlled smoke barriers."
            )
        if risk == "medium":
            return (
                f"COLD CAUTION in {place} ({elev} m): minimum temperature reaches {tmin:.1f} C at {tmin_hour} (daytime high {tmax:.1f} C). "
                f"Protect young {crop} plots overnight."
            )
        return (
            f"SAFE CONDITIONS in {place} ({elev} m) for {crop}: minimum {tmin:.1f} C at {tmin_hour}, high {tmax:.1f} C, peak wind {max_wind:.0f} km/h. "
            f"Best spraying window: {spray_window}."
        )

    # Default: Spanish (base priority)
    if is_diff:
        return (
            f"En {place} ({elev} m), un pronostico comun de celular (GFS 27 km) estima una minima de {gfs_tmin:.1f} C "
            f"porque mezcla valles y nevados en un solo cuadro. Nuestro modelo IA de 3 km ve el relieve real y predice {tmin:.1f} C a las {tmin_hour}."
        )
    if is_spray:
        return (
            f"En {place}, la mejor ventana para fumigar o aplicar abono foliar es {spray_window}. "
            f"Las rafagas maximas llegaran a {max_wind:.0f} km/h; evite fumigar cuando el viento supere los 12 km/h."
        )
    if is_fungal:
        if fungal:
            return (
                f"En {place}, la humedad subira hasta {max_rh:.0f}%, lo que aumenta el riesgo de rancha u hongos en {crop}. "
                "Revise las hojas temprano y evite regar al anochecer."
            )
        return (
            f"En {place}, la humedad maxima sera de {max_rh:.0f}%. Por ahora el riesgo de rancha u hongos en {crop} es bajo."
        )
    if risk == "high":
        return (
            f"ALERTA DE HELADA en {place} ({elev} m) para {crop}: la temperatura bajara hasta {tmin:.1f} C cerca de las {tmin_hour}. "
            "Que hacer antes de las 10:00 p. m.: aplicar riego ligero preventivo al suelo, cubrir almacigos con paja o mantas y preparar humo controlado en bordes de la chacra."
        )
    if risk == "medium":
        return (
            f"PRECAUCION POR FRIO en {place} ({elev} m): la minima llegara a {tmin:.1f} C a las {tmin_hour} (maxima {tmax:.1f} C). "
            f"Proteja los brotes tiernos de {crop} en las zonas mas bajas donde se empoza el aire frio."
        )
    return (
        f"SIN ALERTA DE HELADA en {place} ({elev} m) para {crop}: minima de {tmin:.1f} C ({tmin_hour}), maxima de {tmax:.1f} C "
        f"y viento maximo de {max_wind:.0f} km/h. Mejor horario para fumigar: {spray_window}."
    )
