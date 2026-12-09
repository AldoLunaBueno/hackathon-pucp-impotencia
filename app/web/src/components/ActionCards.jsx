import React from "react";

export default function ActionCards({ t, metrics, selectedCrop, cropRules }) {
  const isLivestock = selectedCrop === "ganado";
  const limit = Math.round(cropRules.max_spray_kmh);
  const frostSteps =
    metrics.frostRisk === "high"
      ? t.actions.frostStepsHigh
      : metrics.frostRisk === "medium"
        ? t.actions.frostStepsMed
        : t.actions.frostStepsLow;

  const sprayTitle = isLivestock ? t.actions.sprayTitleLivestock : t.actions.sprayTitle;
  const sprayGood = isLivestock ? t.actions.sprayGoodLivestock : t.actions.sprayGood;
  const sprayNone = isLivestock ? t.actions.sprayNoneLivestock : t.actions.sprayNone;
  const sprayTip = (isLivestock ? t.actions.sprayTipLivestock : t.actions.sprayTip).replace("{limit}", String(limit));

  const fungalTitle = isLivestock ? t.actions.fungalTitleLivestock : t.actions.fungalTitle;
  const fungalHigh = isLivestock ? t.actions.fungalHighLivestock : t.actions.fungalHigh;
  const fungalLow = isLivestock ? t.actions.fungalLowLivestock : t.actions.fungalLow;
  const fungalTipHigh = isLivestock ? t.actions.fungalTipHighLivestock : t.actions.fungalTipHigh;
  const fungalTipLow = isLivestock ? t.actions.fungalTipLowLivestock : t.actions.fungalTipLow;

  return (
    <section>
      <h3 className="card-title" style={{ marginBottom: 10 }}>
        {t.actionsTitle}
      </h3>
      <div className="action-grid">
        <article className="card">
          <h4 className="card-title">{t.actions.frostTitle}</h4>
          <ul className="action-list">
            {frostSteps.map((step, i) => (
              <li key={i}>{step}</li>
            ))}
          </ul>
        </article>

        <article className="card">
          <h4 className="card-title">{sprayTitle}</h4>
          {metrics.sprayWindow ? (
            <>
              <div className="metric-label">{sprayGood}</div>
              <div className="highlight-pill good">{metrics.sprayWindow}</div>
            </>
          ) : (
            <div className="highlight-pill warn">{sprayNone}</div>
          )}
          <p className="card-sub" style={{ marginBottom: 0 }}>
            {sprayTip}
          </p>
        </article>

        <article className="card">
          <h4 className="card-title">{fungalTitle}</h4>
          <div className={`highlight-pill ${metrics.fungalRisk ? "warn" : "good"}`}>
            {metrics.fungalRisk ? fungalHigh : fungalLow}
          </div>
          <p className="card-sub" style={{ marginBottom: 0 }}>
            {metrics.fungalRisk ? fungalTipHigh : fungalTipLow}
          </p>
        </article>
      </div>
    </section>
  );
}
