"use client";
import Link from "next/link";
import { Outcome, ProfileName, outcomeFor, presetSetting, profiles, samples } from "@/lib/data";
import { useSetting } from "./SettingContext";
import ProfileSwitch from "./ProfileSwitch";

const PROFILE_TEXT: Record<ProfileName, { who: string; text: string }> = {
  defence: {
    who: "When a miss costs more than a false alarm",
    text: "Flags anything doubtful. You review more calls and miss fewer attacks.",
  },
  government: {
    who: "When both mistakes matter",
    text: "A middle setting. Borderline calls are flagged, weak hints are not.",
  },
  enterprise: {
    who: "When customers feel every false alarm",
    text: "Flags only strong evidence. Fewer interruptions, but a subtle attack can slip past.",
  },
};
const LABEL: Record<Outcome, string> = {
  caught: "Caught", missed: "Missed", "false alarm": "False alarm", clear: "Clear",
};

export default function Dial() {
  const { setting, set } = useSetting();
  const results = samples.map((s) => ({ s, ...outcomeFor(s, setting) }));
  const count = (o: Outcome) => results.filter((r) => r.outcome === o).length;
  const attacks = results.filter((r) => r.s.attack).length;

  return (
    <div className="dial">
      <div className="dial-top">
        <ProfileSwitch />
        <label className="slider">
          <span>Alert threshold</span>
          <input type="range" min={0.3} max={0.9} step={0.01} value={setting.t}
            aria-label="Alert threshold"
            onChange={(e) => set({ mode: "custom", t: Number(e.target.value) })} />
          <output>{setting.t.toFixed(2)}{setting.mode === "custom" ? " (custom)" : ""}</output>
        </label>
      </div>
      <div className="presets">
        {(Object.keys(profiles) as ProfileName[]).map((p) => (
          <button key={p} className={setting.mode === p ? "on" : ""} onClick={() => set(presetSetting(p))}>
            <strong>{p}</strong>
            <em>{PROFILE_TEXT[p].who}</em>
            <span>{PROFILE_TEXT[p].text}</span>
          </button>
        ))}
      </div>
      <div className="readout">
        <p className="sum">
          <b>{count("caught")} of {attacks}</b> tampered calls caught.{" "}
          <b>{count("false alarm")}</b> genuine {count("false alarm") === 1 ? "call" : "calls"} flagged by mistake.
        </p>
        <ul className="tiles">
          {results.map((r) => (
            <li key={r.s.id} className={`tile ${r.outcome.replace(" ", "-")}`}>
              <Link href={`/console/?scene=${r.s.id}`}>
                <span className="tile-state">{LABEL[r.outcome]}</span>
                <strong>{r.s.title}</strong>
                <span className="tile-meta">
                  {r.s.attack ? "Tampered" : "Genuine"}
                  {r.top !== null && <> · highest score {r.top.toFixed(2)} vs line {r.line.toFixed(2)}</>}
                </span>
              </Link>
            </li>
          ))}
        </ul>
        <p className="caption">Based on the six example calls on this site. Drag the threshold and watch calls move between caught, missed and false alarm.</p>
      </div>
    </div>
  );
}
