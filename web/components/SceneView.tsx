"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert, Entry, alertLabel, clock, isShown, pretty, settingName, speakerIndex, speakerName,
  thresholdFor,
} from "@/lib/data";
import { useSetting } from "./SettingContext";

const LANE_COLORS = ["#6FA3D6", "#E0A93B", "#8FC9A8"];
const ROW = 14;

function Instrument({
  entry, time, alerts, shown, onSeek, scanning,
}: {
  entry: Entry; time: number; alerts: Alert[]; shown: Set<string>;
  onSeek: (t: number) => void; scanning: boolean;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(900);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el);
    setW(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  const d = entry.duration;
  const x = (t: number) => (t / d) * w;
  const speakers = Array.from(new Set(entry.scene.segments.map((s) => s.speaker)));
  const waveH = 84;
  const lanesTop = waveH + 10;
  const evTop = lanesTop + speakers.length * ROW + 8;
  const h = evTop + (entry.events.length ? 22 : 4);
  const n = entry.peaks.length;
  const ticks: number[] = [];
  for (let t = 0; t <= d; t += d > 40 ? 10 : 5) ticks.push(t);

  return (
    <div className="inst" ref={box}>
      <svg
        width={w} height={h} role="img"
        aria-label="Waveform with speaker lanes and flagged regions"
        onClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          onSeek(((e.clientX - r.left) / r.width) * d);
        }}
      >
        {alerts.map((a) => {
          const on = shown.has(a.id);
          const live = on && time >= a.t[0] && time <= a.t[1];
          const bw = Math.max(4, x(a.t[1]) - x(a.t[0]));
          return (
            <g key={a.id} className={`band ${on ? "on" : "off"} ${live ? "live" : ""}`}>
              <rect x={x(a.t[0])} y={0} width={bw} height={h} className="alert-band" />
              <rect x={x(a.t[0])} y={0} width={bw} height={3} className="alert-cap" />
            </g>
          );
        })}
        {entry.peaks.map((p, i) => {
          const px = ((i + 0.5) / n) * w;
          const hh = Math.max(1.5, p * waveH * 0.95);
          return (
            <line key={i} x1={px} x2={px} y1={waveH / 2 - hh / 2} y2={waveH / 2 + hh / 2}
              stroke={px / w * d <= time ? "#F3F6F3" : "#7E9A92"} strokeWidth={Math.max(1, w / n - 1)} />
          );
        })}
        {speakers.map((sp, row) =>
          entry.scene.segments.filter((s) => s.speaker === sp).map((s, i) => (
            <rect key={`${sp}${i}`} x={x(s.t[0])} y={lanesTop + row * ROW} rx={2}
              width={x(s.t[1]) - x(s.t[0])} height={ROW - 4}
              fill={LANE_COLORS[speakerIndex(sp) % 3]} />
          )),
        )}
        {entry.events.map((ev, i) => (
          <g key={i}>
            <rect x={x(ev.t[0])} y={evTop} width={x(ev.t[1]) - x(ev.t[0])} height={14} rx={7}
              className="ev-pill" />
            {x(ev.t[1]) - x(ev.t[0]) > 54 && (
              <text x={x(ev.t[0]) + 8} y={evTop + 10.5} className="ev-text">{pretty(ev.cls)}</text>
            )}
          </g>
        ))}
        {scanning && <rect className="scan" x={0} y={0} width={w * 0.12} height={h} />}
        <line x1={x(time)} x2={x(time)} y1={0} y2={h} className="playhead" />
      </svg>
      <div className="ticks" aria-hidden>
        {ticks.map((t) => (
          <span key={t} style={{ left: `${(t / d) * 100}%` }}>{clock(t)}</span>
        ))}
      </div>
    </div>
  );
}

export default function SceneView({
  entry, compact = false, feature = false, revealed = true, scanning = false, autoLabel,
}: {
  entry: Entry; compact?: boolean; feature?: boolean; revealed?: boolean;
  scanning?: boolean; autoLabel?: string;
}) {
  const audio = useRef<HTMLAudioElement>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [open, setOpen] = useState<number | null>(null);
  const raf = useRef(0);

  const { setting } = useSetting();
  const profile = settingName(setting);
  const every = revealed ? entry.scene.alerts : [];
  const alerts = every.filter((a) => isShown(a, setting));
  const shown = new Set(alerts.map((a) => a.id));
  const hidden = every.length - alerts.length;
  const flagged = new Set(alerts.flatMap((a) => a.evidence.segments));

  const tick = useCallback(() => {
    if (audio.current) setTime(audio.current.currentTime);
    raf.current = requestAnimationFrame(tick);
  }, []);
  useEffect(() => {
    if (playing) raf.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf.current);
  }, [playing, tick]);
  useEffect(() => {
    const stop = (e: Event) => {
      if ((e as CustomEvent).detail !== entry.id) audio.current?.pause();
    };
    window.addEventListener("echo-play", stop);
    return () => window.removeEventListener("echo-play", stop);
  }, [entry.id]);
  useEffect(() => {
    setTime(0); setPlaying(false); setOpen(null);
  }, [entry.id]);

  const seek = (t: number, play = true) => {
    const a = audio.current;
    if (!a) return;
    a.currentTime = Math.max(0, t);
    setTime(a.currentTime);
    if (play) void a.play();
  };
  const toggle = () => {
    const a = audio.current;
    if (!a) return;
    if (a.paused) void a.play();
    else a.pause();
  };

  const activeIdx = entry.scene.segments.findIndex((s) => time >= s.t[0] && time < s.t[1]);
  const langs = Array.from(new Set(entry.scene.segments.map((s) => s.lang).filter(Boolean)));
  const speakers = new Set(entry.scene.segments.map((s) => s.speaker)).size;

  return (
    <section className={`scene ${compact ? "compact" : ""} ${feature ? "feature" : ""}`}>
      <audio
        ref={audio} src={entry.audio} preload="metadata"
        onPlay={() => {
          setPlaying(true);
          window.dispatchEvent(new CustomEvent("echo-play", { detail: entry.id }));
        }}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
      />
      <div className="panel">
        <div className="panel-head">
          <button className="play" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>
            {playing ? (
              <svg viewBox="0 0 24 24" width="18" height="18"><rect x="6" y="5" width="4" height="14" /><rect x="14" y="5" width="4" height="14" /></svg>
            ) : (
              <svg viewBox="0 0 24 24" width="18" height="18"><path d="M7 4.5v15l12-7.5z" /></svg>
            )}
          </button>
          <div className="panel-title">
            <strong>{entry.title}</strong>
            <span>{clock(time)} / {clock(entry.duration)}</span>
          </div>
          {autoLabel && <span className="panel-tag">{autoLabel}</span>}
        </div>
        <Instrument entry={entry} time={time} alerts={every} shown={shown} onSeek={(t) => seek(t)} scanning={scanning} />
        <div className="legend">
          {Array.from({ length: speakers }).map((_, i) => (
            <span key={i}><i style={{ background: LANE_COLORS[i % 3] }} />Speaker {i + 1}</span>
          ))}
          {alerts.length > 0 && <span><i className="sw-alert" />Flagged</span>}
        </div>
      </div>

      {!revealed ? (
        <p className="pending">Not analysed yet.</p>
      ) : (
        <>
          <div className="verdict">
            {alerts.length === 0 ? (
              <p className="ok"><b>No alerts.</b> Nothing in this scene crossed the {profile} line.</p>
            ) : (
              <p className="bad"><b>{alerts.length} {alerts.length === 1 ? "alert" : "alerts"}.</b> {Array.from(new Set(alerts.map((a) => alertLabel[a.type]))).join(", ")}.</p>
            )}
            {hidden > 0 && (
              <p className="quiet">{hidden} lower-confidence {hidden === 1 ? "note is" : "notes are"} below the {profile} line ({thresholdFor(setting, entry.scene.alerts.find((a) => !shown.has(a.id))!.type).toFixed(2)}). Raise sensitivity to see {hidden === 1 ? "it" : "them"}.</p>
            )}
          </div>

          {alerts.map((a) => (
            <article key={a.id} className={`alert ${!compact && a.evidence.saliency ? "has-spec" : ""}`}>
              <header>
                <h3>{alertLabel[a.type]}</h3>
                <span className="score">{Math.round(a.score * 100)}%</span>
              </header>
              <div className="alert-text">
                <p className="when">{a.t[0].toFixed(1)}s to {a.t[1].toFixed(1)}s</p>
                <p>{a.rationale}</p>
                {!compact && (
                  <dl className="signals">
                    {Object.entries(a.evidence.signals).map(([k, v]) => (
                      <div key={k}><dt>{pretty(k)}</dt><dd>{v.toFixed(2)}</dd></div>
                    ))}
                  </dl>
                )}
                <button className="link" onClick={() => seek(a.t[0] - 1.5)}>Play the flagged moment</button>
              </div>
              {!compact && a.evidence.saliency && (
                <figure className="spec">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={a.evidence.saliency} alt={`Spectrogram with the ${alertLabel[a.type]} region outlined`} loading="lazy" />
                  <figcaption>Spectrogram, flagged region outlined</figcaption>
                </figure>
              )}
            </article>
          ))}

          {!compact && !feature && (
            <>
              <div className="summary">
                <p>
                  {entry.scene.segments.length} turns over {clock(entry.duration)}, {speakers}{" "}
                  {speakers === 1 ? "speaker" : "speakers"}, {langs.map((l) => l!.toUpperCase()).join(" / ")}.
                </p>
              </div>
              <ol className="transcript">
                {entry.scene.segments.map((s, i) => (
                  <li key={i} className={`${i === activeIdx ? "now" : ""} ${flagged.has(i) ? "flag" : ""}`}>
                    <button onClick={() => seek(s.t[0])}>
                      <span className="who" style={{ color: LANE_COLORS[speakerIndex(s.speaker) % 3] }}>
                        {speakerName(s.speaker)}
                      </span>
                      <span className="meta">{clock(s.t[0])} · {s.lang} {s.emotion && s.emotion !== "neutral" ? `· ${s.emotion}` : ""}</span>
                      <span className="text" lang={s.lang === "en" ? "en" : "hi"}>{s.text}</span>
                    </button>
                  </li>
                ))}
              </ol>
              {entry.qa.length > 0 && (
                <div className="qa">
                  <h3>Ask about this call</h3>
                  <div className="qs">
                    {entry.qa.map((item, i) => (
                      <button key={i} className={open === i ? "on" : ""} onClick={() => setOpen(open === i ? null : i)}>{item.q}</button>
                    ))}
                  </div>
                  {open !== null && (
                    <p className="answer">
                      {entry.qa[open].a}{" "}
                      <span className="cites">
                        {entry.qa[open].cites.map((c) => (
                          <button key={c} onClick={() => seek(entry.scene.segments[c].t[0])}>turn {c + 1}</button>
                        ))}
                      </span>
                    </p>
                  )}
                </div>
              )}
            </>
          )}
          {feature && (
            <p className="open-full">
              <a href={`/console/?scene=${entry.id}`}>Open the full analysis with transcript and questions</a>
            </p>
          )}
        </>
      )}
    </section>
  );
}
