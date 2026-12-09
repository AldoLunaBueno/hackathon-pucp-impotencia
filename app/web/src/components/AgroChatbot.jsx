import React, { useEffect, useRef, useState } from "react";
import { localFallbackAdvisor } from "../utils/advisor";
import { speakSummary } from "../utils/climate";

const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

export default function AgroChatbot({ t, lang, placeName, elevationM, cropName, metrics }) {
  const [messages, setMessages] = useState([{ role: "bot", text: t.chat.welcome }]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [listening, setListening] = useState(false);
  const logRef = useRef(null);

  useEffect(() => {
    setMessages([{ role: "bot", text: t.chat.welcome }]);
  }, [lang, t.chat.welcome]);

  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [messages, loading]);

  const buildContext = () => ({
    place_name: placeName,
    elevation_m: elevationM,
    crop_name: cropName,
    min_temp_c: Number(metrics.minTempC.toFixed(1)),
    min_temp_hour: metrics.minTempHour,
    max_temp_c: Number(metrics.maxTempC.toFixed(1)),
    gfs_min_temp_c: Number(metrics.gfsMinTempC.toFixed(1)),
    frost_risk: metrics.frostRisk,
    max_wind_kmh: Math.round(metrics.maxWindKmh),
    max_rh_pct: Math.round(metrics.maxRh),
    spray_window: metrics.sprayWindow || t.actions.sprayNone,
    fungal_risk: metrics.fungalRisk,
  });

  const sendQuestion = async (text) => {
    const clean = text.trim();
    if (!clean || loading) return;

    setMessages((prev) => [...prev, { role: "user", text: clean }]);
    setInput("");
    setLoading(true);

    const ctx = buildContext();
    let reply = null;

    try {
      const resp = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: clean, lang, context: ctx }),
      });
      if (resp.ok) {
        const data = await resp.json();
        if (data && data.reply) {
          reply = data.reply;
        }
      }
    } catch (_) {
      // Fall back cleanly to client-side grounded advisor
    }

    if (!reply) {
      reply = localFallbackAdvisor(clean, lang, ctx);
    }

    setMessages((prev) => [...prev, { role: "bot", text: reply }]);
    setLoading(false);
  };

  const handleVoiceInput = () => {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) return;
    const rec = new SpeechRec();
    rec.lang = lang === "en" ? "en-US" : "es-PE";
    rec.interimResults = false;
    setListening(true);
    rec.onresult = (ev) => {
      const transcript = ev.results?.[0]?.[0]?.transcript || "";
      setListening(false);
      if (transcript) sendQuestion(transcript);
    };
    rec.onerror = () => setListening(false);
    rec.onend = () => setListening(false);
    rec.start();
  };

  const hasSpeechRec =
    typeof window !== "undefined" &&
    Boolean(window.SpeechRecognition || window.webkitSpeechRecognition);

  return (
    <section className="card">
      <h2 className="card-title">{t.chat.title}</h2>
      <p className="card-sub">
        {t.chat.subtitle} ({placeName} · {elevationM} m · {cropName})
      </p>

      <div className="quick-q-grid">
        {t.chat.quickQuestions.map((q, idx) => (
          <button
            key={idx}
            type="button"
            className="quick-q-btn"
            onClick={() => sendQuestion(q)}
            disabled={loading}
          >
            {q}
          </button>
        ))}
      </div>

      <div ref={logRef} className="chat-log">
        {messages.map((m, idx) => (
          <div key={idx} className={`chat-msg ${m.role}`}>
            <div>{m.text}</div>
            {m.role === "bot" && (
              <button
                type="button"
                style={{
                  marginTop: 8,
                  border: "1px solid #cbd5e1",
                  background: "#f8fafc",
                  borderRadius: 8,
                  padding: "4px 10px",
                  fontSize: "0.78rem",
                  fontWeight: 700,
                  cursor: "pointer",
                }}
                onClick={() => speakSummary(m.text, lang)}
              >
                {t.listenReport}
              </button>
            )}
          </div>
        ))}
        {loading && <div className="chat-msg bot">{t.chat.thinking}</div>}
      </div>

      <form
        className="chat-form"
        onSubmit={(e) => {
          e.preventDefault();
          sendQuestion(input);
        }}
      >
        <input
          type="text"
          className="chat-input"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder={t.chat.placeholder}
        />
        {hasSpeechRec && (
          <button
            type="button"
            className="scenario-btn"
            onClick={handleVoiceInput}
            disabled={listening || loading}
          >
            {listening ? t.chat.listening : t.chat.voiceBtn}
          </button>
        )}
        <button type="submit" className="chat-send" disabled={loading}>
          {t.chat.send}
        </button>
      </form>
    </section>
  );
}
