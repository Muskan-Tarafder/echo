"use client";
import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { Setting, presetSetting } from "@/lib/data";

type Ctx = { setting: Setting; set: (s: Setting) => void };
const Context = createContext<Ctx>({ setting: presetSetting("government"), set: () => {} });
const KEY = "echo-setting";

export function SettingProvider({ children }: { children: React.ReactNode }) {
  const [setting, setState] = useState<Setting>(presetSetting("government"));
  useEffect(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(KEY) ?? "null");
      if (saved && typeof saved.t === "number") setState(saved);
    } catch {}
  }, []);
  const set = useCallback((s: Setting) => {
    setState(s);
    try { localStorage.setItem(KEY, JSON.stringify(s)); } catch {}
  }, []);
  return <Context.Provider value={{ setting, set }}>{children}</Context.Provider>;
}

export const useSetting = () => useContext(Context);
