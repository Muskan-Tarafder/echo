"use client";
import { useEffect, useState } from "react";
import ProfileSwitch from "./ProfileSwitch";
import SceneView from "./SceneView";
import { ProfileName, sceneById } from "@/lib/data";

const ATTACKS = [
  { id: "lab_clone", label: "Clone a voice", text: "One turn is replaced with a synthetic copy of the speaker." },
  { id: "lab_splice", label: "Splice a turn", text: "One turn is cut in from a recording made somewhere else." },
  { id: "lab_env", label: "Swap the background", text: "The room is replaced with road noise while the speaker claims to be in an office." },
];

export default function AttackLab() {
  const [attack, setAttack] = useState(ATTACKS[0].id);
  const [profile, setProfile] = useState<ProfileName>("government");
  const [stage, setStage] = useState<"idle" | "running" | "done">("idle");

  useEffect(() => setStage("idle"), [attack]);
  const run = () => {
    setStage("running");
    window.setTimeout(() => setStage("done"), 1400);
  };
  const current = ATTACKS.find((a) => a.id === attack)!;

  return (
    <div className="page">
      <h1 className="page-h">Attack lab</h1>
      <p className="lede small">
        Start from the same untouched call. Apply an attack, then run Echo on both versions.
      </p>
      <div className="attacks" role="radiogroup" aria-label="Attack">
        {ATTACKS.map((a) => (
          <button key={a.id} role="radio" aria-checked={a.id === attack}
            className={a.id === attack ? "on" : ""} onClick={() => setAttack(a.id)}>{a.label}</button>
        ))}
      </div>
      <p className="attack-text">{current.text}</p>
      <div className="demo-bar">
        <button className="run" onClick={run} disabled={stage === "running"}>
          {stage === "running" ? "Analysing both calls" : stage === "done" ? "Run again" : "Run Echo on both"}
        </button>
        <ProfileSwitch value={profile} onChange={setProfile} />
      </div>
      <div className="pair">
        <div>
          <h2>Original</h2>
          <SceneView entry={sceneById("lab_clean")} profile={profile} compact revealed={stage === "done"} scanning={stage === "running"} />
        </div>
        <div>
          <h2>After the attack</h2>
          <SceneView entry={sceneById(attack)} profile={profile} compact revealed={stage === "done"} scanning={stage === "running"} />
        </div>
      </div>
    </div>
  );
}
