import { useCallback, useRef, type CSSProperties, type ReactNode } from "react";

/**
 * Pointer-reactive glow on a card's border (KPI cards of «Обзор» only). Pure CSS variables,
 * no external assets; `prefers-reduced-motion` turns it into a static hover border.
 */
export function GlowingEffect({ children, className = "", testId }: { children: ReactNode; className?: string; testId?: string }) {
  const ref = useRef<HTMLDivElement | null>(null);
  const onMove = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    const el = ref.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    el.style.setProperty("--gx", `${e.clientX - r.left}px`);
    el.style.setProperty("--gy", `${e.clientY - r.top}px`);
  }, []);
  return (
    <div ref={ref} className={`glow-card ${className}`} onPointerMove={onMove} data-testid={testId}>
      <span className="glow-ring" aria-hidden="true" />
      {children}
    </div>
  );
}

/**
 * Animated beam running around the frame — shown ONLY while a solver run or an ML inference is
 * in flight; the parent unmounts it the moment the request settles (success or error).
 */
export function BorderBeam({ active, duration = 2.4 }: { active: boolean; duration?: number }) {
  if (!active) return null;
  return <span className="border-beam" aria-hidden="true" data-testid="border-beam" style={{ "--beam-dur": `${duration}s` } as CSSProperties} />;
}
