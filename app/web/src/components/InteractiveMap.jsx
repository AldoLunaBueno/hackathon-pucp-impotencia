import React, { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import {
  formatPeruHourShort,
  rhToColorRgba,
  sampleGfsAtLatLon,
  tempToColorRgba,
  windFromCompass,
  windSpeedKmh,
  windToColorRgba,
} from "../utils/climate";

const KEY_MARKERS = new Set([
  "huaraz",
  "caraz",
  "yungay",
  "carhuaz",
  "catac",
  "chavin",
  "huari",
  "chacas",
  "pariacoto",
  "huascaran",
]);

function buildOverlayDataUrl(scenario, grid, tIdx, layer, source, frostThresholdC) {
  const [wrfH, wrfW] = scenario.wrf_shape; // 70, 35
  const scale = 6;
  const cw = wrfW * scale;
  const ch = wrfH * scale;

  const off = document.createElement("canvas");
  off.width = wrfW;
  off.height = wrfH;
  const octx = off.getContext("2d");
  const img = octx.createImageData(wrfW, wrfH);

  let frostPixels = 0;

  for (let r = 0; r < wrfH; r++) {
    // WRF row 0 = South, canvas y 0 = North (top)
    const cy = wrfH - 1 - r;
    const lat = grid.wrf_lats[r];
    for (let c = 0; c < wrfW; c++) {
      const flat = r * wrfW + c;
      let tempC;
      let rh;
      let uMs;
      let vMs;

      if (source === "gfs") {
        const g = sampleGfsAtLatLon(scenario, grid, tIdx, lat, grid.wrf_lons[c]);
        tempC = g.tempC;
        rh = g.rh;
        uMs = g.uMs;
        vMs = g.vMs;
      } else {
        tempC = scenario.wrf.tc10[tIdx][flat] / 10;
        rh = scenario.wrf.rh[tIdx][flat];
        uMs = scenario.wrf.u10[tIdx][flat] / 10;
        vMs = scenario.wrf.v10[tIdx][flat] / 10;
      }

      if (tempC <= frostThresholdC) frostPixels += 1;

      let rgba;
      if (layer === "temp") {
        rgba = tempToColorRgba(tempC);
      } else if (layer === "frost") {
        if (tempC <= frostThresholdC) {
          rgba = [220, 38, 38, 210];
        } else if (tempC <= frostThresholdC + 2.5) {
          rgba = [245, 158, 11, 155];
        } else {
          rgba = [22, 163, 74, 55];
        }
      } else if (layer === "rh") {
        rgba = rhToColorRgba(rh);
      } else {
        rgba = windToColorRgba(windSpeedKmh(uMs, vMs));
      }

      const idx = (cy * wrfW + c) * 4;
      img.data[idx] = rgba[0];
      img.data[idx + 1] = rgba[1];
      img.data[idx + 2] = rgba[2];
      img.data[idx + 3] = rgba[3];
    }
  }
  octx.putImageData(img, 0, 0);

  const canvas = document.createElement("canvas");
  canvas.width = cw;
  canvas.height = ch;
  const ctx = canvas.getContext("2d");
  // Keep blocky pixels for GFS 27 km to make the resolution contrast unmistakable
  ctx.imageSmoothingEnabled = source === "ai" && layer !== "frost";
  ctx.drawImage(off, 0, 0, cw, ch);

  // Draw crisp wind direction arrows on wind layer
  if (layer === "wind") {
    ctx.strokeStyle = "rgba(15, 23, 42, 0.85)";
    ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
    ctx.lineWidth = 1.5;
    for (let r = 3; r < wrfH; r += 5) {
      const cy = (wrfH - 1 - r + 0.5) * scale;
      for (let c = 2; c < wrfW; c += 4) {
        const cx = (c + 0.5) * scale;
        let uMs;
        let vMs;
        if (source === "gfs") {
          const g = sampleGfsAtLatLon(scenario, grid, tIdx, grid.wrf_lats[r], grid.wrf_lons[c]);
          uMs = g.uMs;
          vMs = g.vMs;
        } else {
          const flat = r * wrfW + c;
          uMs = scenario.wrf.u10[tIdx][flat] / 10;
          vMs = scenario.wrf.v10[tIdx][flat] / 10;
        }
        const spd = Math.hypot(uMs, vMs);
        if (spd < 0.4) continue;
        const len = Math.min(18, 6 + spd * 1.4);
        const dx = (uMs / spd) * len;
        const dy = -(vMs / spd) * len; // canvas y points south
        ctx.beginPath();
        ctx.moveTo(cx - dx * 0.4, cy - dy * 0.4);
        ctx.lineTo(cx + dx * 0.6, cy + dy * 0.6);
        ctx.stroke();

        const ang = Math.atan2(dy, dx);
        const ex = cx + dx * 0.6;
        const ey = cy + dy * 0.6;
        ctx.beginPath();
        ctx.moveTo(ex, ey);
        ctx.lineTo(ex - 4.5 * Math.cos(ang - 0.55), ey - 4.5 * Math.sin(ang - 0.55));
        ctx.lineTo(ex - 4.5 * Math.cos(ang + 0.55), ey - 4.5 * Math.sin(ang + 0.55));
        ctx.closePath();
        ctx.fill();
      }
    }
  }

  return {
    dataUrl: canvas.toDataURL("image/png"),
    frostPct: Math.round((100 * frostPixels) / (wrfH * wrfW)),
  };
}

export default function InteractiveMap({
  t,
  scenario,
  grid,
  communities,
  selectedPixel,
  cropRules,
  onPickMapPoint,
  onSelectCommunity,
}) {
  const [layer, setLayer] = useState("temp");
  const [source, setSource] = useState("ai");
  const [tIdx, setTIdx] = useState(0);
  const [playing, setPlaying] = useState(false);

  const mapContainerRef = useRef(null);
  const mapRef = useRef(null);
  const overlayRef = useRef(null);
  const selectedPinRef = useRef(null);
  const communityLayerRef = useRef(null);

  const nHours = scenario.times_lima.length;
  const safeIdx = Math.min(tIdx, Math.max(0, nHours - 1));

  useEffect(() => {
    setTIdx(0);
    setPlaying(false);
  }, [scenario.id]);

  useEffect(() => {
    if (!playing) return undefined;
    const timer = setInterval(() => {
      setTIdx((prev) => (prev + 1) % nHours);
    }, 650);
    return () => clearInterval(timer);
  }, [playing, nHours]);

  const bounds = useMemo(() => {
    const minLat = Math.min(...grid.wrf_lats);
    const maxLat = Math.max(...grid.wrf_lats);
    const minLon = Math.min(...grid.wrf_lons);
    const maxLon = Math.max(...grid.wrf_lons);
    return [
      [minLat, minLon],
      [maxLat, maxLon],
    ];
  }, [grid]);

  // Initialize Leaflet map once
  useEffect(() => {
    if (!mapContainerRef.current || mapRef.current) return undefined;

    const map = L.map(mapContainerRef.current, {
      center: [-9.35, -77.55],
      zoom: 9,
      minZoom: 8,
      maxZoom: 13,
      zoomControl: true,
    });

    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap",
      maxZoom: 18,
    }).addTo(map);

    map.fitBounds(bounds, { padding: [12, 12] });

    map.on("click", (ev) => {
      const { lat, lng } = ev.latlng;
      const minLat = Math.min(...grid.wrf_lats);
      const maxLat = Math.max(...grid.wrf_lats);
      const minLon = Math.min(...grid.wrf_lons);
      const maxLon = Math.max(...grid.wrf_lons);
      if (lat < minLat || lat > maxLat || lng < minLon || lng > maxLon) return;

      let bestR = 0;
      let minDr = 1e9;
      for (let r = 0; r < grid.wrf_lats.length; r++) {
        const d = Math.abs(grid.wrf_lats[r] - lat);
        if (d < minDr) {
          minDr = d;
          bestR = r;
        }
      }
      let bestC = 0;
      let minDc = 1e9;
      for (let c = 0; c < grid.wrf_lons.length; c++) {
        const d = Math.abs(grid.wrf_lons[c] - lng);
        if (d < minDc) {
          minDc = d;
          bestC = c;
        }
      }
      onPickMapPoint(bestR, bestC);
    });

    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
      overlayRef.current = null;
      selectedPinRef.current = null;
      communityLayerRef.current = null;
    };
  }, [bounds, grid, onPickMapPoint]);

  // Community markers
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (communityLayerRef.current) {
      communityLayerRef.current.remove();
    }
    const group = L.layerGroup();
    communities.forEach((comm) => {
      if (!KEY_MARKERS.has(comm.id)) return;
      const marker = L.circleMarker([comm.grid_lat, comm.grid_lon], {
        radius: 6,
        color: "#0f172a",
        weight: 2,
        fillColor: "#ffffff",
        fillOpacity: 0.95,
      });
      marker.bindTooltip(`${comm.name} (${comm.elevation_m} m)`, {
        direction: "top",
        offset: [0, -6],
      });
      marker.on("click", (ev) => {
        L.DomEvent.stopPropagation(ev);
        onSelectCommunity(comm.id);
      });
      marker.addTo(group);
    });
    group.addTo(map);
    communityLayerRef.current = group;
  }, [communities, onSelectCommunity]);

  // Highlight active selected pixel
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !selectedPixel) return;
    if (selectedPinRef.current) {
      selectedPinRef.current.remove();
    }
    selectedPinRef.current = L.circleMarker([selectedPixel.lat, selectedPixel.lon], {
      radius: 10,
      color: "#ffffff",
      weight: 3,
      fillColor: "#dc2626",
      fillOpacity: 0.95,
    }).addTo(map);
  }, [selectedPixel]);

  // Update canvas heatmap overlay
  const { dataUrl, frostPct } = useMemo(
    () => buildOverlayDataUrl(scenario, grid, safeIdx, layer, source, cropRules.frost_c),
    [scenario, grid, safeIdx, layer, source, cropRules.frost_c]
  );

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (!overlayRef.current) {
      overlayRef.current = L.imageOverlay(dataUrl, bounds, { opacity: 0.78, interactive: false }).addTo(map);
    } else {
      overlayRef.current.setUrl(dataUrl);
    }
  }, [dataUrl, bounds]);

  // Current hour values at selected pixel
  const curPt = selectedPixel.series[safeIdx] || selectedPixel.series[0];
  const windDirWord = t.compass[curPt.windDir] || curPt.windDir;

  const legendStyle =
    layer === "temp"
      ? "linear-gradient(90deg, #312e81, #2563eb, #06b6d4, #22c55e, #eab308, #f97316, #dc2626)"
      : layer === "frost"
        ? "linear-gradient(90deg, #dc2626 0%, #dc2626 35%, #f59e0b 35%, #f59e0b 65%, #16a34a 65%)"
        : layer === "rh"
          ? "linear-gradient(90deg, #d97706, #facc15, #38bdf8, #1d4ed8)"
          : "linear-gradient(90deg, #22c55e, #eab308, #f97316, #b91c1c)";

  const legendLeft =
    layer === "temp"
      ? `-10 °C (${t.map.legendCold})`
      : layer === "frost"
        ? t.map.legendFrostYes
        : layer === "rh"
          ? `15% (${t.map.legendDry})`
          : `0 km/h (${t.map.legendCalm})`;

  const legendRight =
    layer === "temp"
      ? `26 °C (${t.map.legendWarm})`
      : layer === "frost"
        ? t.map.legendSafe
        : layer === "rh"
          ? `100% (${t.map.legendHumid})`
          : `40+ km/h (${t.map.legendStrong})`;

  return (
    <section className="card">
      <h2 className="card-title">{t.map.title}</h2>
      <p className="card-sub">{t.map.subtitle}</p>

      <div className="map-controls">
        {[
          ["temp", t.map.layerTemp],
          ["frost", t.map.layerFrost],
          ["rh", t.map.layerRh],
          ["wind", t.map.layerWind],
        ].map(([k, label]) => (
          <button
            key={k}
            type="button"
            className={`chip-btn ${layer === k ? "active" : ""}`}
            onClick={() => setLayer(k)}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="map-controls">
        <button
          type="button"
          className={`scenario-btn ${source === "ai" ? "active" : ""}`}
          onClick={() => setSource("ai")}
        >
          {t.map.sourceAI}
        </button>
        <button
          type="button"
          className={`scenario-btn ${source === "gfs" ? "active" : ""}`}
          onClick={() => setSource("gfs")}
        >
          {t.map.sourceGFS}
        </button>
      </div>

      <div ref={mapContainerRef} className="map-frame" />

      <div className="legend-bar">
        <span>{legendLeft}</span>
        <div className="legend-gradient" style={{ background: legendStyle }} />
        <span>{legendRight}</span>
      </div>

      <div className="timeline-bar">
        <div className="timeline-top">
          <strong>
            {t.map.hourLabel}: {formatPeruHourShort(curPt.lima)}
          </strong>
          <button
            type="button"
            className="chip-btn active"
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? t.map.pause : t.map.play}
          </button>
        </div>

        <input
          type="range"
          className="range-slider"
          min={0}
          max={Math.max(0, nHours - 1)}
          value={safeIdx}
          onChange={(e) => {
            setPlaying(false);
            setTIdx(Number(e.target.value));
          }}
        />

        <div className="metrics-grid">
          <div className="metric-box">
            <div className="metric-label">{t.map.selectedPixel}</div>
            <div className="metric-value" style={{ fontSize: "1.25rem" }}>
              {curPt.tempC.toFixed(1)} °C
            </div>
            <div className="metric-sub">
              {t.elevationLabel}: {selectedPixel.elevationM} m
            </div>
          </div>

          <div className="metric-box">
            <div className="metric-label">{t.map.layerRh}</div>
            <div className="metric-value" style={{ fontSize: "1.25rem" }}>
              {Math.round(curPt.rh)}%
            </div>
            <div className="metric-sub">GFS: {Math.round(curPt.gfsRh)}%</div>
          </div>

          <div className="metric-box">
            <div className="metric-label">{t.map.layerWind}</div>
            <div className="metric-value" style={{ fontSize: "1.25rem" }}>
              {Math.round(curPt.windKmh)} km/h
            </div>
            <div className="metric-sub">
              {t.map.windFrom} {windDirWord}
            </div>
          </div>

          <div className="metric-box">
            <div className="metric-label">{t.map.frostArea}</div>
            <div className="metric-value" style={{ fontSize: "1.25rem" }}>
              {frostPct}%
            </div>
            <div className="metric-sub">&lt;= {cropRules.frost_c} °C</div>
          </div>
        </div>
      </div>
    </section>
  );
}
