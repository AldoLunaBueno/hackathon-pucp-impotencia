import React from "react";
import { LANGUAGES } from "../i18n/translations";

export default function Header({
  t,
  lang,
  onLangChange,
  largeText,
  onToggleLargeText,
  scenarioId,
  availableScenarios,
  onScenarioChange,
  isLiveBackend,
  refreshing,
  onRefresh,
}) {
  return (
    <>
      <header className="topbar">
        <div className="container topbar-inner">
          <div className="brand-group">
            <div className="brand-mark" aria-hidden="true">
              <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                <path d="M3 19L9.5 7L14 14L17 10L21 19H3Z" />
                <path d="M9.5 7L11.5 10.2L8.5 11.2L9.5 7Z" fill="currentColor" />
              </svg>
            </div>
            <div>
              <h1 className="brand-title">{t.brandTitle}</h1>
              <p className="brand-sub">{t.brandSubtitle}</p>
            </div>
          </div>

          <div className="topbar-controls">
            <div className="lang-switcher" role="group" aria-label="Language">
              {LANGUAGES.map((item) => (
                <button
                  key={item.code}
                  type="button"
                  className={`lang-btn ${lang === item.code ? "active" : ""}`}
                  onClick={() => onLangChange(item.code)}
                  title={item.label}
                >
                  {item.short}
                </button>
              ))}
            </div>

            <button
              type="button"
              className="pill-btn"
              onClick={onToggleLargeText}
              aria-pressed={largeText}
            >
              {largeText ? t.normalText : t.largeText} (A+)
            </button>
          </div>
        </div>
      </header>

      <div className="subbar">
        <div className="container subbar-inner">
          <div className="scenario-group">
            {availableScenarios.includes("live") && (
              <button
                type="button"
                className={`scenario-btn ${scenarioId === "live" ? "active" : ""}`}
                onClick={() => onScenarioChange("live")}
              >
                {t.scenarioLive}
              </button>
            )}
            {availableScenarios.includes("frost_case") && (
              <button
                type="button"
                className={`scenario-btn ${scenarioId === "frost_case" ? "active" : ""}`}
                onClick={() => onScenarioChange("frost_case")}
              >
                {t.scenarioFrost}
              </button>
            )}
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <span className="status-chip">
              {isLiveBackend ? t.liveBadge : t.snapshotBadge}
            </span>
            {isLiveBackend && (
              <button
                type="button"
                className="scenario-btn"
                onClick={onRefresh}
                disabled={refreshing}
              >
                {refreshing ? t.refreshing : t.refreshBtn}
              </button>
            )}
          </div>
        </div>
      </div>
    </>
  );
}
