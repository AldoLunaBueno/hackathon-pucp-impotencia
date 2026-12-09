import React, { useEffect, useState } from "react";
import { formatPeruHourShort, formatPeruHourSpoken, formatTempSpoken, speakSummary } from "../utils/climate";

export default function RiskHero({ t, lang, placeName, elevationM, cropName, metrics }) {
  const [speaking, setSpeaking] = useState(false);

  useEffect(() => {
    return () => {
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, [lang, placeName, cropName]);

  const riskCopy = t.risk[metrics.frostRisk];
  const windDirWord = t.compass[metrics.maxWindDir] || metrics.maxWindDir;
  const diffAbs = Math.abs(metrics.tempDiffVsGfs).toFixed(1);
  const diffDirection = metrics.tempDiffVsGfs < 0 ? t.compareCard.colder : t.compareCard.warmer;

  const handleSpeak = () => {
    if (speaking) {
      window.speechSynthesis.cancel();
      setSpeaking(false);
      return;
    }
    const minSpoken = formatPeruHourSpoken(metrics.minTempLima, lang);
    const maxSpoken = formatPeruHourSpoken(metrics.maxTempLima, lang);
    const spraySpoken =
      metrics.sprayStartLima && metrics.sprayEndLima
        ? `${t.actions.sprayGood}: ${formatPeruHourSpoken(metrics.sprayStartLima, lang)}.`
        : t.actions.sprayNone;
    const kmhWord = lang === "en" ? "kilometers per hour" : "kilómetros por hora";
    const text = [
      `${placeName}, ${elevationM} ${lang === "en" ? "meters" : "metros"}.`,
      `${riskCopy.badge}. ${riskCopy.headline}.`,
      `${t.metrics.minTemp}: ${formatTempSpoken(metrics.minTempC, lang)}, el ${minSpoken}.`,
      `${t.metrics.maxTemp}: ${formatTempSpoken(metrics.maxTempC, lang)}, el ${maxSpoken}.`,
      `${t.metrics.maxWind}: ${Math.round(metrics.maxWindKmh)} ${kmhWord}.`,
      spraySpoken,
    ].join(" ");
    setSpeaking(true);
    speakSummary(text, lang, () => setSpeaking(false));
  };

  return (
    <>
      <section className={`hero-card risk-${metrics.frostRisk}`}>
        <div className="hero-top">
          <span className="risk-badge">{riskCopy.badge}</span>
          <button
            type="button"
            className={`audio-btn ${speaking ? "speaking" : ""}`}
            onClick={handleSpeak}
          >
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
              <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
              <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
              <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
            </svg>
            {speaking ? t.stopAudio : t.listenReport}
          </button>
        </div>

        <h2 className="hero-headline">
          {placeName} ({elevationM} m) · {cropName}
        </h2>
        <p className="hero-summary">
          <strong>{riskCopy.headline}.</strong> {riskCopy.summary}
        </p>

        <div className="metrics-grid">
          <div className="metric-box">
            <div className="metric-label">{t.metrics.minTemp}</div>
            <div className="metric-value">{metrics.minTempC.toFixed(1)} °C</div>
            <div className="metric-sub">
              {t.metrics.atHour}: {formatPeruHourShort(metrics.minTempLima, lang)}
            </div>
          </div>

          <div className="metric-box">
            <div className="metric-label">{t.metrics.maxTemp}</div>
            <div className="metric-value">{metrics.maxTempC.toFixed(1)} °C</div>
            <div className="metric-sub">
              {t.metrics.atHour}: {formatPeruHourShort(metrics.maxTempLima, lang)}
            </div>
          </div>

          <div className="metric-box">
            <div className="metric-label">{t.metrics.maxWind}</div>
            <div className="metric-value">{Math.round(metrics.maxWindKmh)} km/h</div>
            <div className="metric-sub">
              {t.map.windFrom} {windDirWord}
            </div>
          </div>

          <div className="metric-box">
            <div className="metric-label">{t.metrics.maxRh}</div>
            <div className="metric-value">{Math.round(metrics.maxRh)}%</div>
            <div className="metric-sub">{t.metrics.peruTime}</div>
          </div>
        </div>
      </section>

      <section className="card">
        <h3 className="card-title">{t.compareCard.title}</h3>
        <div className="compare-grid">
          <div className="compare-box gfs">
            <div className="metric-label">{t.compareCard.gfsLabel}</div>
            <div className="compare-big">{metrics.gfsMinTempC.toFixed(1)} °C</div>
            <div className="metric-sub">{t.metrics.minTemp}</div>
          </div>

          <div className="compare-box ai">
            <div className="metric-label">{t.compareCard.aiLabel}</div>
            <div className="compare-big">{metrics.minTempC.toFixed(1)} °C</div>
            <div className="metric-sub">
              {t.compareCard.diffNote}: {diffAbs} °C {diffDirection}
            </div>
          </div>
        </div>

        <div className="compare-callout">
          {metrics.gfsMissedFrost ? t.compareCard.blindAlert : t.compareCard.bothMatch}
        </div>
      </section>
    </>
  );
}
