import raw from "../public/data/scenes.json";

export type Segment = {
  t: [number, number];
  speaker: string | null;
  lang: string | null;
  text: string | null;
  emotion: string | null;
  events: string[];
  spoof_score: number | null;
  speaker_sim: number | null;
};
export type Alert = {
  id: string;
  type: string;
  t: [number, number];
  score: number;
  evidence: { segments: number[]; signals: Record<string, number>; saliency: string | null };
  rationale: string;
};
export type Entry = {
  id: string;
  group: "sample" | "lab";
  attack: boolean;
  title: string;
  blurb: string;
  audio: string;
  duration: number;
  peaks: number[];
  events: { t: [number, number]; cls: string }[];
  scene: { clip_id: string; segments: Segment[]; alerts: Alert[] };
  qa: { q: string; a: string; cites: number[] }[];
};
export type ProfileName = "defence" | "government" | "enterprise";

const data = raw as unknown as {
  profiles: Record<ProfileName, Record<string, number>>;
  scenes: Entry[];
};

export const profiles = data.profiles;
export const samples = data.scenes.filter((s) => s.group === "sample");
export const sceneById = (id: string) => data.scenes.find((s) => s.id === id)!;

export const alertLabel: Record<string, string> = {
  deepfake: "Synthetic voice",
  splice: "Edited recording",
  speaker_inconsistency: "Speaker changed",
  env_mismatch: "Background mismatch",
  stress: "Vocal stress",
};

export type Setting = { mode: ProfileName | "custom"; t: number };
export const presetSetting = (mode: ProfileName): Setting => ({ mode, t: profiles[mode].deepfake });
export const thresholdFor = (s: Setting, type: string) =>
  s.mode === "custom" ? s.t : (profiles[s.mode][type] ?? 0.5);
export const isShown = (a: Alert, s: Setting) => a.score >= thresholdFor(s, a.type);
export const visibleAlerts = (entry: Entry, s: Setting) =>
  entry.scene.alerts.filter((a) => isShown(a, s));
export const settingName = (s: Setting) => (s.mode === "custom" ? "custom" : s.mode);

const AUTH_TYPES = ["deepfake", "splice", "env_mismatch", "speaker_inconsistency"];
export type Outcome = "caught" | "missed" | "false alarm" | "clear";
export const outcomeFor = (entry: Entry, s: Setting): { outcome: Outcome; top: number | null; line: number } => {
  const alerts = entry.scene.alerts.filter((a) => AUTH_TYPES.includes(a.type));
  const top = alerts.length ? alerts.reduce((m, a) => (a.score > m.score ? a : m)) : null;
  const flagged = alerts.some((a) => isShown(a, s));
  const line = top ? thresholdFor(s, top.type) : thresholdFor(s, "deepfake");
  const outcome: Outcome = entry.attack ? (flagged ? "caught" : "missed") : flagged ? "false alarm" : "clear";
  return { outcome, top: top ? top.score : null, line };
};

export const speakerIndex = (id: string | null) => (id ? Number(id.split("_")[1]) || 0 : 0);
export const speakerName = (id: string | null) => `Speaker ${speakerIndex(id) + 1}`;
export const clock = (s: number) =>
  `${Math.floor(s / 60)}:${Math.floor(s % 60).toString().padStart(2, "0")}`;
export const pretty = (s: string) => s.replace(/_/g, " ");
