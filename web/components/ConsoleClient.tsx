"use client";
import { useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import ProfileSwitch from "./ProfileSwitch";
import SceneView from "./SceneView";
import { ProfileName, samples, sceneById } from "@/lib/data";

export default function ConsoleClient() {
  const params = useSearchParams();
  const initial = params.get("scene");
  const [id, setId] = useState(samples.some((s) => s.id === initial) ? initial! : "loan");
  const [profile, setProfile] = useState<ProfileName>("government");
  const [picked, setPicked] = useState<string | null>(null);
  const file = useRef<HTMLInputElement>(null);

  return (
    <div className="page">
      <h1 className="page-h">Console</h1>
      <div className="console-grid">
        <aside className="picker">
          <h2>Example calls</h2>
          <ul>
            {samples.map((s) => (
              <li key={s.id}>
                <button className={s.id === id ? "on" : ""} onClick={() => setId(s.id)}>
                  <strong>{s.title}</strong>
                  <span>{s.blurb}</span>
                </button>
              </li>
            ))}
          </ul>
          <div className="upload">
            <h2>Your own audio</h2>
            <button className="ghost" onClick={() => file.current?.click()}>Choose a file</button>
            <input ref={file} type="file" accept="audio/*" hidden
              onChange={(e) => setPicked(e.target.files?.[0]?.name ?? null)} />
            {picked && (
              <p className="note">
                <b>{picked}</b> was not uploaded. Analysis of your own audio isn&rsquo;t open
                yet, so only the example calls are available. Follow the{" "}
                <a href="https://github.com/Muskan-Tarafder/echo">repository</a> for access.
              </p>
            )}
          </div>
        </aside>
        <div className="main">
          <div className="demo-bar">
            <p>Alert profile</p>
            <ProfileSwitch value={profile} onChange={setProfile} />
          </div>
          <SceneView entry={sceneById(id)} profile={profile} />
        </div>
      </div>
    </div>
  );
}
