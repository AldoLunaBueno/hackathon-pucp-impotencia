import React, { useCallback, useEffect, useMemo, useState } from "react";
import ActionCards from "./components/ActionCards";
import AgroChatbot from "./components/AgroChatbot";
import CommunityCropBar from "./components/CommunityCropBar";
import ForecastCharts from "./components/ForecastCharts";
import Header from "./components/Header";
import InteractiveMap from "./components/InteractiveMap";
import RiskHero from "./components/RiskHero";
import { TRANSLATIONS } from "./i18n/translations";
import { extractPixelSeries, summarizeAgroMetrics } from "./utils/climate";

const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

function TabIcon({ name }) {
  if (name === "home") {
    return (
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
        <path d="M3 10.5L12 3l9 7.5V21h-6v-6H9v6H3V10.5z" />
      </svg>
    );
  }
  if (name === "map") {
    return (
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
        <polygon points="1 6 8 3 16 6 23 3 23 18 16 21 8 18 1 21 1 6" />
        <line x1="8" y1="3" x2="8" y2="18" />
        <line x1="16" y1="6" x2="16" y2="21" />
      </svg>
    );
  }
  if (name === "charts") {
    return (
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
        <polyline points="3 17 9 11 13 15 21 7" />
        <polyline points="15 7 21 7 21 13" />
      </svg>
    );
  }
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
    </svg>
  );
}

export default function App() {
  const [lang, setLang] = useState("es");
  const [largeText, setLargeText] = useState(false);
  const [activeTab, setActiveTab] = useState("home");

  const [payload, setPayload] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [isLiveBackend, setIsLiveBackend] = useState(false);
  const [refreshing, setRefreshing] = useState(false);

  const [scenarioId, setScenarioId] = useState("live");
  const [selectedCommunityId, setSelectedCommunityId] = useState("huaraz");
  const [customPoint, setCustomPoint] = useState(null);
  const [selectedCrop, setSelectedCrop] = useState("papa");

  const t = TRANSLATIONS[lang] || TRANSLATIONS.es;

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    // 1. Try live Python backend (/api/forecast) if running locally or via VITE_API_URL
    try {
      const resp = await fetch(`${API_BASE}/api/forecast`, { cache: "no-store" });
      if (resp.ok) {
        const ctype = resp.headers.get("content-type") || "";
        if (ctype.includes("application/json")) {
          const data = await resp.json();
          if (data && data.scenarios) {
            setPayload(data);
            setIsLiveBackend(true);
            setLoading(false);
            return;
          }
        }
      }
    } catch (_) {
      // Expected on static Vercel hosting without external Python URL
    }

    // 2. Load verified models/modelo.pt static snapshot bundled in public/data/
    try {
      const snap = await fetch("/data/forecast_snapshot.json");
      if (!snap.ok) throw new Error(`HTTP ${snap.status}`);
      const data = await snap.json();
      setPayload(data);
      setIsLiveBackend(false);
      setLoading(false);
    } catch (err) {
      setError(String(err));
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle("large-text", largeText);
    return () => document.documentElement.classList.remove("large-text");
  }, [largeText]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await fetch(`${API_BASE}/api/forecast/refresh`, { method: "POST" });
      await loadData();
    } finally {
      setRefreshing(false);
    }
  };

  const availableScenarios = useMemo(
    () => (payload ? Object.keys(payload.scenarios) : []),
    [payload]
  );

  const scenario = useMemo(() => {
    if (!payload) return null;
    return payload.scenarios[scenarioId] || payload.scenarios[availableScenarios[0]];
  }, [payload, scenarioId, availableScenarios]);

  const selectedCommunity = useMemo(() => {
    if (!payload) return null;
    return (
      payload.communities.find((c) => c.id === selectedCommunityId) ||
      payload.communities[0]
    );
  }, [payload, selectedCommunityId]);

  const activeRow = customPoint ? customPoint.row : selectedCommunity?.row ?? 27;
  const activeCol = customPoint ? customPoint.col : selectedCommunity?.col ?? 18;

  const pixelData = useMemo(() => {
    if (!scenario || !payload) return null;
    return extractPixelSeries(scenario, payload.grid, activeRow, activeCol);
  }, [scenario, payload, activeRow, activeCol]);

  const cropRules = useMemo(() => {
    if (!payload) return { frost_c: 0, caution_c: 2.5, max_spray_kmh: 12, fungal_rh: 85 };
    return payload.crops[selectedCrop] || payload.crops.papa;
  }, [payload, selectedCrop]);

  const metrics = useMemo(() => {
    if (!pixelData) return null;
    return summarizeAgroMetrics(pixelData, cropRules);
  }, [pixelData, cropRules]);

  const handlePickMapPoint = useCallback(
    (row, col) => {
      if (!payload) return;
      const wrfW = scenario.wrf_shape[1];
      const elev = payload.grid.dem_m[row * wrfW + col];
      setCustomPoint({ row, col, elevationM: elev });
    },
    [payload, scenario]
  );

  const handleScenarioChange = useCallback((nextId) => {
    setScenarioId(nextId);
    if (nextId === "frost_case") {
      // Auto-focus a real freezing zone where GFS 27 km missed the frost (-1.3 C vs +3.7 C)
      setCustomPoint(null);
      setSelectedCommunityId("laguna69");
      setSelectedCrop("papa");
    }
  }, []);

  const handleSelectCommunity = useCallback((id) => {
    setCustomPoint(null);
    setSelectedCommunityId(id);
  }, []);

  if (loading) {
    return (
      <div className="app-shell">
        <div className="container" style={{ paddingTop: 48, textAlign: "center" }}>
          <h2>PachaQaway · 3 km</h2>
          <p>Cargando pronóstico de la Cordillera Blanca...</p>
        </div>
      </div>
    );
  }

  if (error || !payload || !scenario || !pixelData || !metrics) {
    return (
      <div className="app-shell">
        <div className="container" style={{ paddingTop: 48 }}>
          <div className="card">
            <h2>Error cargando datos del modelo</h2>
            <p>{error || "No se encontró forecast_snapshot.json"}</p>
            <button type="button" className="chat-send" onClick={loadData}>
              Reintentar
            </button>
          </div>
        </div>
      </div>
    );
  }

  const placeName = customPoint
    ? t.customMapPoint
    : `${selectedCommunity.name} (${selectedCommunity.zone})`;
  const cropName = t.crops[selectedCrop]?.name || selectedCrop;

  const tabItems = [
    ["home", t.tabs.home],
    ["map", t.tabs.map],
    ["charts", t.tabs.charts],
    ["chat", t.tabs.chat],
  ];

  return (
    <div className="app-shell">
      <Header
        t={t}
        lang={lang}
        onLangChange={setLang}
        largeText={largeText}
        onToggleLargeText={() => setLargeText((v) => !v)}
        scenarioId={scenario.id}
        availableScenarios={availableScenarios}
        onScenarioChange={handleScenarioChange}
        isLiveBackend={isLiveBackend}
        refreshing={refreshing}
        onRefresh={handleRefresh}
      />

      <div className="container">
        <nav className="desktop-tabs" aria-label="Main navigation">
          {tabItems.map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={`nav-tab ${activeTab === id ? "active" : ""}`}
              onClick={() => setActiveTab(id)}
            >
              <TabIcon name={id} />
              <span>{label}</span>
            </button>
          ))}
        </nav>

        <main className="main-content">
          {scenario.id === "frost_case" && (
            <div className="scenario-banner">
              <div>{t.frostCaseBanner}</div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 10 }}>
                <button
                  type="button"
                  className="chip-btn"
                  onClick={() => {
                    setCustomPoint(null);
                    setSelectedCommunityId("laguna69");
                    setSelectedCrop("papa");
                  }}
                >
                  {t.frostChipInvisible}
                </button>
                <button
                  type="button"
                  className="chip-btn"
                  onClick={() => {
                    setCustomPoint(null);
                    setSelectedCommunityId("chavin");
                    setSelectedCrop("maiz");
                  }}
                >
                  {t.frostChipValley}
                </button>
                <button
                  type="button"
                  className="chip-btn"
                  onClick={() => {
                    setCustomPoint(null);
                    setSelectedCommunityId("chacas");
                    setSelectedCrop("papa");
                  }}
                >
                  {t.frostChipFalseAlarm}
                </button>
              </div>
            </div>
          )}

          <CommunityCropBar
            t={t}
            communities={payload.communities}
            selectedCommunityId={selectedCommunityId}
            customPoint={customPoint}
            onSelectCommunity={handleSelectCommunity}
            selectedCrop={selectedCrop}
            onSelectCrop={setSelectedCrop}
          />

          {activeTab === "home" && (
            <>
              <RiskHero
                t={t}
                lang={lang}
                placeName={placeName}
                elevationM={pixelData.elevationM}
                cropName={cropName}
                metrics={metrics}
              />
              <ActionCards
                t={t}
                metrics={metrics}
                selectedCrop={selectedCrop}
                cropRules={cropRules}
              />
            </>
          )}

          {activeTab === "map" && (
            <InteractiveMap
              t={t}
              scenario={scenario}
              grid={payload.grid}
              communities={payload.communities}
              selectedPixel={pixelData}
              cropRules={cropRules}
              onPickMapPoint={handlePickMapPoint}
              onSelectCommunity={handleSelectCommunity}
            />
          )}

          {activeTab === "charts" && (
            <ForecastCharts
              t={t}
              pixelData={pixelData}
              cropRules={cropRules}
              selectedCrop={selectedCrop}
              cropName={cropName}
            />
          )}

          {activeTab === "chat" && (
            <AgroChatbot
              t={t}
              lang={lang}
              placeName={placeName}
              elevationM={pixelData.elevationM}
              cropName={cropName}
              metrics={metrics}
            />
          )}
        </main>
      </div>

      <footer className="footer">
        <div className="container">
          <div>{t.footer.modelNote}</div>
          <div style={{ marginTop: 4 }}>
            {t.footer.dataNote} · {scenario.source_note}
            {payload.model_meta?.nested_cv_score
              ? ` · CV: ${payload.model_meta.nested_cv_score}`
              : ""}
          </div>
        </div>
      </footer>

      <nav className="mobile-nav" aria-label="Mobile navigation">
        {tabItems.map(([id, label]) => (
          <button
            key={id}
            type="button"
            className={`mobile-tab ${activeTab === id ? "active" : ""}`}
            onClick={() => setActiveTab(id)}
          >
            <TabIcon name={id} />
            <span>{label}</span>
          </button>
        ))}
      </nav>
    </div>
  );
}
