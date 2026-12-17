"use client";
import { useState } from "react";
import ProfileSwitch from "./ProfileSwitch";
import SceneView from "./SceneView";
import { ProfileName, sceneById } from "@/lib/data";

export default function HomeDemo() {
  const [profile, setProfile] = useState<ProfileName>("government");
  return (
    <section className="demo">
      <div className="demo-bar">
        <p>Press play. The marked stretch is where the caller&rsquo;s voice stops being theirs.</p>
        <ProfileSwitch value={profile} onChange={setProfile} />
      </div>
      <SceneView entry={sceneById("loan")} profile={profile} feature />
    </section>
  );
}
