import React from "react";

const CROP_KEYS = ["papa", "maiz", "quinua", "ganado"];

export default function CommunityCropBar({
  t,
  communities,
  selectedCommunityId,
  customPoint,
  onSelectCommunity,
  selectedCrop,
  onSelectCrop,
}) {
  return (
    <section className="card">
      <div className="selector-grid">
        <div>
          <label className="field-label" htmlFor="community-select">
            {t.selectCommunity}
          </label>
          <select
            id="community-select"
            className="big-select"
            value={customPoint ? "__custom__" : selectedCommunityId}
            onChange={(e) => {
              if (e.target.value !== "__custom__") {
                onSelectCommunity(e.target.value);
              }
            }}
          >
            {customPoint && (
              <option value="__custom__">
                {t.customMapPoint} ({customPoint.elevationM} m)
              </option>
            )}
            {communities.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name} — {c.zone} ({c.elevation_m} m)
              </option>
            ))}
          </select>
        </div>

        <div>
          <span className="field-label">{t.selectCrop}</span>
          <div className="crop-grid">
            {CROP_KEYS.map((key) => {
              const info = t.crops[key];
              return (
                <button
                  key={key}
                  type="button"
                  className={`crop-btn ${selectedCrop === key ? "active" : ""}`}
                  onClick={() => onSelectCrop(key)}
                >
                  <span className="crop-name">{info.name}</span>
                  <span className="crop-detail">{info.detail}</span>
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
}
