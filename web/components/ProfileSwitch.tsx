"use client";
import { ProfileName, presetSetting, profiles } from "@/lib/data";
import { useSetting } from "./SettingContext";

export default function ProfileSwitch() {
  const { setting, set } = useSetting();
  return (
    <div className="seg" role="radiogroup" aria-label="Alert profile">
      {(Object.keys(profiles) as ProfileName[]).map((p) => (
        <button key={p} role="radio" aria-checked={setting.mode === p}
          className={setting.mode === p ? "on" : ""} onClick={() => set(presetSetting(p))}>{p}</button>
      ))}
    </div>
  );
}
