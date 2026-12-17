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

export const visibleAlerts = (entry: Entry, profile: ProfileName) =>
  entry.scene.alerts.filter((a) => a.score >= (profiles[profile][a.type] ?? 0.5));

export const speakerIndex = (id: string | null) => (id ? Number(id.split("_")[1]) || 0 : 0);
export const speakerName = (id: string | null) => `Speaker ${speakerIndex(id) + 1}`;
export const clock = (s: number) =>
  `${Math.floor(s / 60)}:${Math.floor(s % 60).toString().padStart(2, "0")}`;
export const pretty = (s: string) => s.replace(/_/g, " ");
