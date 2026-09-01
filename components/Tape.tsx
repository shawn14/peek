// Raw run-recording lines with prefix-based highlighting.
// The tapes on the agent chapters are unedited output of the real runs.
export function Tape({ lines, className = "" }: { lines: string[]; className?: string }) {
  const cls = (line: string): string => {
    if (/^\s*(you|task)>/.test(line)) return "text-emerald-700 font-semibold";
    if (/^\s*intern>/.test(line)) return "text-zinc-900 font-semibold";
    if (line.includes("⚠") || line.includes("✂")) return "text-amber-600 font-semibold";
    if (line.slice(0, 8).includes("│") || /^\s*[┌└]─/.test(line)) return "text-violet-600";
    if (/\[step \d+ ·|\[\d+ input tokens/.test(line)) return "text-violet-700";
    if (/^\s*→/.test(line) || line.includes("[auto-approved")) return "text-zinc-400";
    return "text-zinc-600";
  };
  return (
    <pre
      className={`rounded-lg border border-zinc-200 bg-zinc-50 text-[12.5px] leading-relaxed font-mono overflow-x-auto p-4 ${className}`}
    >
      {lines.map((l, i) => (
        <div key={i} className={cls(l)}>
          {l || " "}
        </div>
      ))}
    </pre>
  );
}

// Small inline context-size meter: one bar per model call.
export function TokenMeter({
  values,
  max,
  label,
}: {
  values: number[];
  max?: number;
  label?: string;
}) {
  const top = max ?? Math.max(...values, 1);
  return (
    <div>
      {label && (
        <div className="text-xs uppercase tracking-wider text-zinc-500 mb-1">{label}</div>
      )}
      <div className="flex items-end gap-1 h-16">
        {values.map((v, i) => (
          <div key={i} className="flex flex-col items-center gap-0.5">
            <span className="text-[10px] font-mono text-zinc-400 tabular-nums">
              {v >= 1000 ? `${(v / 1000).toFixed(1)}k` : v}
            </span>
            <div
              className="w-7 rounded-t bg-emerald-600"
              style={{ height: `${Math.max(4, (v / top) * 48)}px` }}
            />
          </div>
        ))}
      </div>
    </div>
  );
}
