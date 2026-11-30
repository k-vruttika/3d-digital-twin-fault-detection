/**
 * A KPI number that glides to a new value instead of jumping (250 ms, ease-out). The data is never
 * held back: the element's accessible label and `data-value` carry the new value at once, a
 * missing value shows "–" immediately, and with prefers-reduced-motion the number simply changes.
 */
import { useEffect, useRef, useState } from "react";

const DURATION_MS = 250;
const easeOut = (t: number): number => 1 - (1 - t) ** 3;

function reducedMotion(): boolean {
  try {
    return typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
  } catch {
    return false;
  }
}

export function AnimatedNumber({ value, decimals, testId }: { value: number | null; decimals: number; testId?: string }) {
  const [shown, setShown] = useState<number | null>(value);
  const from = useRef<number | null>(value);
  const raf = useRef<number | null>(null);

  useEffect(() => {
    const start = from.current;
    if (value === null || start === null || typeof requestAnimationFrame !== "function" || reducedMotion()) {
      from.current = value;
      setShown(value);
      return;
    }
    const t0 = performance.now();
    const step = (now: number): void => {
      const t = Math.min(1, (now - t0) / DURATION_MS);
      const v = start + (value - start) * easeOut(t);
      from.current = v;
      setShown(v);
      if (t < 1) raf.current = requestAnimationFrame(step);
    };
    raf.current = requestAnimationFrame(step);
    return () => {
      if (raf.current !== null) cancelAnimationFrame(raf.current);
    };
  }, [value]);

  const exact = value === null ? "–" : value.toFixed(decimals);
  return (
    <span className="anum" data-value={exact} aria-label={exact} data-testid={testId}>
      <span aria-hidden="true">{shown === null || value === null ? "–" : shown.toFixed(decimals)}</span>
    </span>
  );
}
