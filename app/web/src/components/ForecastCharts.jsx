import React from "react";
import { formatHourOnly, formatPeruHourShort } from "../utils/climate";

function buildPath(points) {
  return points
    .map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`)
    .join(" ");
}

export default function ForecastCharts({ t, pixelData, cropRules, selectedCrop, cropName }) {
  const { series } = pixelData;
  const n = series.length;
  const isLivestock = selectedCrop === "ganado";
  const windLimit = Math.round(cropRules.max_spray_kmh);
  const rhLimit = Math.round(cropRules.fungal_rh);

  const tempGuide = t.charts.tempGuide
    .replace("{frost}", String(cropRules.frost_c))
    .replace("{crop}", cropName);
  const windRhGuide = (isLivestock ? t.charts.windRhGuideLivestock : t.charts.windRhGuideCrop)
    .replace("{limit}", String(windLimit))
    .replace("{rh}", String(rhLimit));
  const sprayBandLabel = (isLivestock ? t.charts.sprayBandLivestock : t.charts.sprayBandCrop)
    .replace("{limit}", String(windLimit));

  const width = 760;
  const height = 264;
  const padL = 54;
  const padR = 48;
  const padT = 22;
  const padB = 36;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  // Temperature scale
  const allTemps = [
    ...series.map((s) => s.tempC),
    ...series.map((s) => s.gfsTempC),
    cropRules.frost_c,
  ];
  const tMin = Math.floor(Math.min(...allTemps) - 2);
  const tMax = Math.ceil(Math.max(...allTemps) + 2);
  const xOf = (i) => padL + (i / Math.max(1, n - 1)) * plotW;
  const yTemp = (val) => padT + ((tMax - val) / Math.max(1, tMax - tMin)) * plotH;

  const aiPts = series.map((s, i) => [xOf(i), yTemp(s.tempC)]);
  const gfsPts = series.map((s, i) => [xOf(i), yTemp(s.gfsTempC)]);
  const yFrost = yTemp(cropRules.frost_c);

  // Wind (0..45 km/h) & RH (0..100%)
  const wMax = Math.max(30, Math.ceil(Math.max(...series.map((s) => s.windKmh)) / 5) * 5 + 5);
  const yWind = (val) => padT + ((wMax - val) / wMax) * plotH;
  const yRh = (val) => padT + ((100 - val) / 100) * plotH;
  const windPts = series.map((s, i) => [xOf(i), yWind(s.windKmh)]);
  const rhPts = series.map((s, i) => [xOf(i), yRh(s.rh)]);
  const ySpray = yWind(cropRules.max_spray_kmh);

  const tickStep = Math.max(1, Math.round(n / 8));
  const tableRows = series.filter((_, idx) => idx % 3 === 0);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <section className="card">
        <h2 className="card-title">{t.charts.tempTitle}</h2>
        <p className="chart-guide">{tempGuide}</p>
        <div className="chart-legend">
          <span>
            <span className="legend-dot" style={{ background: "#1a4b6e", height: 5 }} />
            {t.charts.aiSeries}
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#6b7280", height: 3 }} />
            {t.charts.gfsSeries}
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#dc2626", height: 3 }} />
            {t.charts.frostThreshold} ({cropRules.frost_c} °C)
          </span>
        </div>

        <div className="chart-wrap">
          <svg viewBox={`0 0 ${width} ${height}`} style={{ width: "100%", minWidth: 520, height: "auto" }}>
            {/* Frost danger zone shading */}
            <rect
              x={padL}
              y={Math.max(padT, Math.min(padT + plotH, yFrost))}
              width={plotW}
              height={Math.max(0, padT + plotH - Math.max(padT, yFrost))}
              fill="rgba(220, 38, 38, 0.10)"
            />

            {/* Horizontal grid lines */}
            {[0, 0.25, 0.5, 0.75, 1].map((f, idx) => {
              const val = tMax - f * (tMax - tMin);
              const y = padT + f * plotH;
              return (
                <g key={idx}>
                  <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#e5e7eb" strokeWidth="1" />
                  <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="12" fill="#4b5563" fontWeight="700">
                    {val.toFixed(0)}°
                  </text>
                </g>
              );
            })}

            {/* Frost threshold dashed line */}
            <line
              x1={padL}
              y1={yFrost}
              x2={width - padR}
              y2={yFrost}
              stroke="#dc2626"
              strokeWidth="2"
              strokeDasharray="6 4"
            />

            {/* GFS 27 km dashed line */}
            <path
              d={buildPath(gfsPts)}
              fill="none"
              stroke="#6b7280"
              strokeWidth="2.5"
              strokeDasharray="5 5"
            />

            {/* AI 3 km thick line */}
            <path d={buildPath(aiPts)} fill="none" stroke="#1a4b6e" strokeWidth="3.5" />

            {/* X-axis ticks */}
            {series.map((s, i) =>
              i % tickStep === 0 ? (
                <text
                  key={i}
                  x={xOf(i)}
                  y={height - 10}
                  textAnchor="middle"
                  fontSize="12"
                  fill="#4b5563"
                  fontWeight="700"
                >
                  {formatHourOnly(s.lima)}
                </text>
              ) : null
            )}
          </svg>
        </div>
      </section>

      <section className="card">
        <h2 className="card-title">{t.charts.windRhTitle}</h2>
        <p className="chart-guide">{windRhGuide}</p>
        <div className="chart-legend">
          <span>
            <span className="legend-dot" style={{ background: "#d97706", height: 5 }} />
            {t.charts.windSeries}
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#0284c7", height: 4 }} />
            {t.charts.rhSeries}
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#16a34a", height: 8 }} />
            {sprayBandLabel}
          </span>
        </div>

        <div className="chart-wrap">
          <svg viewBox={`0 0 ${width} ${height}`} style={{ width: "100%", minWidth: 520, height: "auto" }}>
            <text x={padL} y={13} fontSize="11" fill="#b45309" fontWeight="800">
              km/h
            </text>
            <text x={width - padR} y={13} textAnchor="end" fontSize="11" fill="#0369a1" fontWeight="800">
              % RH
            </text>
            <rect
              x={padL}
              y={Math.max(padT, ySpray)}
              width={plotW}
              height={Math.max(0, padT + plotH - Math.max(padT, ySpray))}
              fill="rgba(22, 163, 74, 0.12)"
            />
            <line
              x1={padL}
              y1={ySpray}
              x2={width - padR}
              y2={ySpray}
              stroke="#16a34a"
              strokeWidth="1.8"
              strokeDasharray="5 4"
            />

            {[0, 0.25, 0.5, 0.75, 1].map((f, idx) => {
              const wVal = wMax * (1 - f);
              const rhVal = 100 * (1 - f);
              const y = padT + f * plotH;
              return (
                <g key={idx}>
                  <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#e5e7eb" strokeWidth="1" />
                  <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="11" fill="#b45309" fontWeight="700">
                    {wVal.toFixed(0)}
                  </text>
                  <text x={width - 4} y={y + 4} textAnchor="end" fontSize="11" fill="#0369a1" fontWeight="700">
                    {rhVal.toFixed(0)}%
                  </text>
                </g>
              );
            })}

            <path d={buildPath(rhPts)} fill="none" stroke="#0284c7" strokeWidth="2.8" />
            <path d={buildPath(windPts)} fill="none" stroke="#d97706" strokeWidth="3.2" />

            {series.map((s, i) =>
              i % tickStep === 0 ? (
                <text
                  key={i}
                  x={xOf(i)}
                  y={height - 10}
                  textAnchor="middle"
                  fontSize="12"
                  fill="#4b5563"
                  fontWeight="700"
                >
                  {formatHourOnly(s.lima)}
                </text>
              ) : null
            )}
          </svg>
        </div>
      </section>

      <section className="card">
        <h3 className="card-title">{t.charts.tableTitle}</h3>
        <div className="chart-wrap">
          <table className="easy-table">
            <thead>
              <tr>
                <th>{t.charts.colHour}</th>
                <th>{t.charts.colTemp}</th>
                <th>{t.charts.colWind}</th>
                <th>{t.charts.colRh}</th>
                <th>{t.charts.colStatus}</th>
              </tr>
            </thead>
            <tbody>
              {tableRows.map((pt) => {
                const statusClass =
                  pt.tempC <= cropRules.frost_c
                    ? "frost"
                    : pt.tempC <= cropRules.caution_c
                      ? "cold"
                      : "ok";
                const statusLabel =
                  statusClass === "frost"
                    ? t.charts.statusFrost
                    : statusClass === "cold"
                      ? t.charts.statusCold
                      : t.charts.statusOk;
                return (
                  <tr key={pt.utc}>
                    <td>
                      <strong>{formatPeruHourShort(pt.lima)}</strong>
                    </td>
                    <td>{pt.tempC.toFixed(1)} °C</td>
                    <td>{Math.round(pt.windKmh)} km/h</td>
                    <td>{Math.round(pt.rh)}%</td>
                    <td>
                      <span className={`tag-status ${statusClass}`}>{statusLabel}</span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
