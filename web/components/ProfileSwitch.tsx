"use client";
import { ProfileName, profiles } from "@/lib/data";

export default function ProfileSwitch({
  value, onChange,
}: { value: ProfileName; onChange: (p: ProfileName) => void }) {
  return (
    <div className="seg" role="radiogroup" aria-label="Alert profile">
      {(Object.keys(profiles) as ProfileName[]).map((p) => (
        <button key={p} role="radio" aria-checked={value === p}
          className={value === p ? "on" : ""} onClick={() => onChange(p)}>{p}</button>
      ))}
    </div>
  );
}
