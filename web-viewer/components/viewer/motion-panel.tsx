"use client";

import "uplot/dist/uPlot.min.css";

import { useEffect, useRef, useState } from "react";
import uPlot from "uplot";

import { number } from "@/lib/format";
import type { LoadedScene } from "@/lib/scene/load";
import type { PlaybackClock } from "@/lib/viewer/clock";
import { Close, Download } from "../icons";

type Props = {
  data: LoadedScene;
  clock: PlaybackClock;
  selected: number | null;
  labels: Record<number, string>;
  onSelect: (id: number | null) => void;
};

const SERIES_ORDER = [
  "speed", "height",
  "left_knee", "right_knee", "left_ankle", "right_ankle", "left_hip", "right_hip",
  "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "trunk_lean",
];

/** A measure plotted on one row: a left/right pair of joints, or one whole-body series. */
type Measure = { key: string; label: string; unit: string; pair: boolean; digits: number };
const GROUPS: { name: string; measures: Measure[] }[] = [
  {
    name: "Lower limb",
    measures: [
      { key: "knee", label: "Knee flexion", unit: "°", pair: true, digits: 0 },
      { key: "ankle", label: "Ankle dorsiflexion", unit: "°", pair: true, digits: 0 },
      { key: "hip", label: "Hip flexion", unit: "°", pair: true, digits: 0 },
    ],
  },
  {
    name: "Upper limb",
    measures: [
      { key: "shoulder", label: "Shoulder elevation", unit: "°", pair: true, digits: 0 },
      { key: "elbow", label: "Elbow flexion", unit: "°", pair: true, digits: 0 },
    ],
  },
  {
    name: "Body",
    measures: [
      { key: "trunk_lean", label: "Trunk lean", unit: "°", pair: false, digits: 0 },
      { key: "speed", label: "Speed", unit: " m/s", pair: false, digits: 1 },
      { key: "height", label: "Pelvis height", unit: " m", pair: false, digits: 2 },
    ],
  },
];
const LEFT = "#2d5bff";
const RIGHT = "#e8590c";
const AXIS = 44; // px of the value axis, drawn in the right end of the label column so plots line up with the timeline

function download(name: string, text: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

/** x (seconds) and y arrays for one person's series, with gaps between visible spans. */
function seriesData(data: LoadedScene, person: number, key: string): [number[], (number | null)[]] {
  const track = data.people[person];
  const values = data.metrics?.people[person]?.series[key] ?? [];
  const fps = data.scene.fps;
  const xs: number[] = [];
  const ys: (number | null)[] = [];
  for (let i = 0; i < track.frames.length; i++) {
    if (i > 0 && track.frames[i] !== track.frames[i - 1] + 1) {
      xs.push((track.frames[i - 1] + 0.5) / fps);
      ys.push(null);
    }
    xs.push(track.frames[i] / fps);
    ys.push(values[i] ?? null);
  }
  return [xs, ys];
}

/** Every person's measures as one JSON file. */
export function exportAllMotion(data: LoadedScene, labels: Record<number, string>) {
  const payload = data.scene.people.map((p) => ({
    id: p.id,
    label: labels[p.id] ?? p.label,
    frames: Array.from(data.people[p.id].frames),
    summary: p.summary,
    series: data.metrics?.people[p.id]?.series ?? {},
  }));
  download("kinesia_motion.json", JSON.stringify({ fps: data.scene.fps, people: payload }), "application/json");
}

export function MotionPanel({ data, clock, selected, labels, onSelect }: Props) {
  const people = data.scene.people;

  function exportCsv(person: number) {
    const track = data.people[person];
    const series = data.metrics?.people[person]?.series ?? {};
    const keys = SERIES_ORDER.filter((k) => series[k]);
    const rows = [["frame", "time_s", ...keys].join(",")];
    for (let i = 0; i < track.frames.length; i++) {
      rows.push([track.frames[i], (track.frames[i] / data.scene.fps).toFixed(3), ...keys.map((k) => series[k][i])].join(","));
    }
    const name = (labels[person] ?? people[person].label).replace(/\s+/g, "_");
    download(`${name}_motion.csv`, rows.join("\n"), "text/csv");
  }

  if (selected === null) return null;

  const person = people[selected];
  const s = person.summary;
  return (
    <section className="panel motion-panel">
      <header className="panel-head">
        <h3>
          <i className="swatch" style={{ background: person.color }} /> {labels[selected] ?? person.label}
        </h3>
        <span className="panel-actions">
          <button className="btn btn-sm btn-ghost" onClick={() => exportCsv(selected)} title="This person's measures as CSV">
            <Download size={14} /> CSV
          </button>
          <button className="icon-btn" onClick={() => onSelect(null)} title="Close (Esc)">
            <Close size={15} />
          </button>
        </span>
      </header>
      <div className="stats">
        <div><span>Seen</span><strong className="tabular">{number(s.visible_seconds, 1)} s</strong></div>
        <div><span>Distance</span><strong className="tabular">{number(s.distance_m, 0)} m</strong></div>
        <div><span>Mean speed</span><strong className="tabular">{number(s.mean_speed, 1)} m/s</strong></div>
        <div><span>Top speed</span><strong className="tabular">{number(s.top_speed, 1)} m/s</strong></div>
        <div><span>Height</span><strong className="tabular">{number(s.height_m, 2)} m</strong></div>
        <div>
          <span>Jumps</span>
          <strong className="tabular">
            {s.jumps.length}
            {s.jumps.length ? <small> · {Math.round(s.highest_jump_m * 100)} cm</small> : null}
          </strong>
        </div>
      </div>
      {s.jumps.length > 0 && (
        <div className="jumps">
          {s.jumps.slice(0, 8).map((j) => (
            <button key={j.frame} className="pill" onClick={() => clock.seek(j.frame / data.scene.fps)}>
              Jump {Math.round(j.height * 100)} cm · {(j.frame / data.scene.fps).toFixed(1)} s
            </button>
          ))}
        </div>
      )}
    </section>
  );
}

function seriesKeys(m: Measure): string[] {
  return m.pair ? [`left_${m.key}`, `right_${m.key}`] : [m.key];
}

function ticksFor(duration: number): number[] {
  const step = duration > 120 ? 30 : duration > 40 ? 10 : duration > 12 ? 5 : 1; // the timeline's ruler
  const out: number[] = [];
  for (let t = 0; t <= duration + 1e-6; t += step) out.push(t);
  return out;
}

function MeasureRow({ data, clock, person, measure }: { data: LoadedScene; clock: PlaybackClock; person: number; measure: Measure }) {
  const host = useRef<HTMLDivElement>(null);
  const line = useRef<HTMLDivElement>(null);
  const values = useRef<HTMLSpanElement[]>([]);
  const plot = useRef<uPlot | null>(null);
  const keys = seriesKeys(measure);
  const colours = measure.pair ? [LEFT, RIGHT] : [data.scene.people[person].color];

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    const columns = keys.map((k) => seriesData(data, person, k));
    const options: uPlot.Options = {
      width: el.clientWidth,
      height: 96,
      padding: [10, 0, 6, 0],
      legend: { show: false },
      cursor: { drag: { x: false, y: false }, points: { show: false }, y: false },
      scales: { x: { time: false, min: 0, max: clock.duration } },
      axes: [
        { size: 0, grid: { stroke: "#eef0f4" }, ticks: { show: false }, splits: () => ticksFor(clock.duration), values: (_u, v) => v.map(() => "") },
        {
          size: AXIS, gap: 6, stroke: "#858c99", font: "11px Inter, system-ui, sans-serif",
          grid: { stroke: "#eef0f4" }, ticks: { show: false },
          values: (_u, v) => v.map((x) => `${x}${measure.unit.trim() === "°" ? "°" : ""}`),
        },
      ],
      series: [{}, ...keys.map((_k, i) => ({ stroke: colours[i], width: 2, spanGaps: false, points: { show: false } }))],
    };
    plot.current?.destroy();
    plot.current = new uPlot(options, [columns[0][0], ...columns.map((c) => c[1] as number[])], el);
    const resize = new ResizeObserver(() => plot.current?.setSize({ width: el.clientWidth, height: 96 }));
    resize.observe(el);
    return () => {
      resize.disconnect();
      plot.current?.destroy();
      plot.current = null;
    };
    // keys and colours follow from measure and person
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, person, measure, clock.duration]);

  useEffect(() => {
    const track = data.people[person];
    const series = data.metrics?.people[person]?.series ?? {};
    let raf = 0;
    const loop = () => {
      raf = requestAnimationFrame(loop);
      const t = clock.now();
      const u = plot.current;
      if (u && line.current) {
        line.current.style.transform = `translateX(${u.bbox.left / devicePixelRatio + u.valToPos(t, "x")}px)`;
        line.current.style.top = `${u.bbox.top / devicePixelRatio}px`;
        line.current.style.height = `${u.bbox.height / devicePixelRatio}px`;
      }
      const frame = Math.round(t * data.scene.fps);
      const i = track.frames.indexOf(frame);
      keys.forEach((k, j) => {
        const el = values.current[j];
        if (!el) return;
        const v = i >= 0 ? series[k]?.[i] : undefined;
        el.textContent = v === undefined || v === null ? "–" : `${number(v, measure.digits)}${measure.unit}`;
      });
    };
    loop();
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [clock, data, person, measure]);

  return (
    <div className="measure-row">
      <div className="measure-label">
        <strong>{measure.label}</strong>
        <div className="measure-values tabular">
          {keys.map((k, j) => (
            <span key={k} style={{ color: colours[j] }}>
              {measure.pair && <em>{j === 0 ? "L" : "R"}</em>}
              <span ref={(el) => { if (el) values.current[j] = el; }}>–</span>
            </span>
          ))}
        </div>
      </div>
      <div
        className="measure-chart"
        onClick={(e) => {
          const u = plot.current;
          if (!u) return;
          const rect = (e.currentTarget as HTMLDivElement).getBoundingClientRect();
          clock.seek(u.posToVal(e.clientX - rect.left - u.bbox.left / devicePixelRatio, "x"));
        }}
      >
        <div ref={host} />
        <div ref={line} className="chart-playhead" />
      </div>
    </div>
  );
}

/** Joint angles and body measures of one person, full width under the timeline, on the timeline's time axis. */
export function BiomechanicsPanel({ data, clock, selected, labels }: { data: LoadedScene; clock: PlaybackClock; selected: number | null; labels: Record<number, string> }) {
  const [chosen, setChosen] = useState<string[]>(["knee", "ankle"]);
  const people = data.scene.people;
  const person = selected ?? (people.length === 1 ? people[0].id : null);
  const series = person === null ? {} : data.metrics?.people[person]?.series ?? {};
  const has = (m: Measure) => seriesKeys(m).every((k) => series[k]);
  const all = GROUPS.flatMap((g) => g.measures);
  const toggle = (key: string) => setChosen((c) => (c.includes(key) ? c.filter((k) => k !== key) : [...c, key]));

  return (
    <section className="biomech">
      <div className="biomech-head">
        <div className="biomech-title">
          <strong>Biomechanics</strong>
          {person !== null && (
            <span className="faint">
              <i className="swatch" style={{ background: people[person].color }} /> {labels[person] ?? people[person].label}
            </span>
          )}
        </div>
        <div className="biomech-picker">
          {GROUPS.map((g) => (
            <div key={g.name} className="biomech-group">
              <span className="faint">{g.name}</span>
              {g.measures.map((m) => (
                <button
                  key={m.key}
                  className={`pill${chosen.includes(m.key) ? " on" : ""}`}
                  disabled={person !== null && !has(m)}
                  onClick={() => toggle(m.key)}
                >
                  {m.label.replace(/ (flexion|dorsiflexion|elevation)$/, "")}
                </button>
              ))}
            </div>
          ))}
          <span className="biomech-legend">
            <span style={{ color: LEFT }}>━ Left</span>
            <span style={{ color: RIGHT }}>━ Right</span>
          </span>
        </div>
      </div>
      {person === null ? (
        <p className="biomech-empty faint">Select a person, in the scene or the list, to plot their joint angles.</p>
      ) : (
        <div className="biomech-rows">
          {all
            .filter((m) => chosen.includes(m.key) && has(m))
            .map((m) => (
              <MeasureRow key={m.key} data={data} clock={clock} person={person} measure={m} />
            ))}
        </div>
      )}
    </section>
  );
}
