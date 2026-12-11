"use client";

import Link from "next/link";
import { useEffect, useState, type ReactNode } from "react";

export type GpuState = { ok: boolean; label: string; detail: string };

/** Whether analyses can run here (null while checking), refreshed every minute. */
export function useGpu(): GpuState | null {
  const [state, setState] = useState<GpuState | null>(null);
  useEffect(() => {
    let alive = true;
    const load = () =>
      fetch("/api/gpu")
        .then((r) => r.json())
        .then((value: GpuState) => alive && setState(value))
        .catch(() => alive && setState({ ok: false, label: "GPU status unavailable", detail: "The Kinesia server did not answer." }));
    load();
    const timer = setInterval(load, 60_000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, []);
  return state;
}

/** The GPU (or the configured runner) and the model files, as a status chip. */
export function GpuBadge() {
  const state = useGpu();
  if (!state) {
    return (
      <span className="chip">
        <span className="dot pulse" /> Checking the GPU
      </span>
    );
  }
  return (
    <span className={`chip ${state.ok ? "ok" : "warn"}`} title={state.detail}>
      <span className="dot" />
      {state.label}
    </span>
  );
}

/** The Kinesia mark: a runner's keypoints in a camera viewfinder, recording. Same drawing as app/icon.svg. */
function Logo() {
  const joints: [number, number, number][] = [
    [71, 26, 7.5], [66, 40, 4.5], [84, 52, 4.5], [96, 44, 5], [50, 48, 4.5], [40, 62, 5],
    [58, 70, 5], [78, 82, 4.5], [74, 104, 5], [46, 90, 4.5], [28, 92, 5],
  ];
  return (
    <svg className="brand-mark" viewBox="0 0 128 128" fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path strokeWidth={3} d="M10 28V10H28 M100 10H118V28 M118 100V118H100 M28 118H10V100" />
      <circle cx={20} cy={21} r={4} fill="#E5322D" stroke="none" />
      <text x={28} y={25} fill="#E5322D" stroke="none" fontFamily="Helvetica, Arial, sans-serif" fontWeight={700} fontSize={11} letterSpacing={0.5}>REC</text>
      <path strokeWidth={4} d="M66 40 L58 70 M66 40 L84 52 L96 44 M66 40 L50 48 L40 62 M58 70 L78 82 L74 104 M58 70 L46 90 L28 92" />
      <g fill="currentColor" stroke="none">
        {joints.map(([x, y, r]) => <circle key={`${x},${y}`} cx={x} cy={y} r={r} />)}
      </g>
    </svg>
  );
}

export function Topbar({ children }: { children?: ReactNode }) {
  return (
    <header className="topbar">
      <Link href="/" className="brand">
        <Logo />
        Kinesia
      </Link>
      {children}
      <div className="topbar-spacer" />
      <GpuBadge />
    </header>
  );
}
