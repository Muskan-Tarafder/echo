"use client";
import ProfileSwitch from "./ProfileSwitch";
import SceneView from "./SceneView";
import { sceneById } from "@/lib/data";

export default function HomeDemo() {
  return (
    <section className="demo">
      <div className="demo-bar">
        <p>Press play. The shaded stretch is where the caller&rsquo;s voice stops being theirs.</p>
        <ProfileSwitch />
      </div>
      <SceneView entry={sceneById("loan")} feature />
    </section>
  );
}
