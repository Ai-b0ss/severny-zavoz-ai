import { useLayoutEffect, useRef, type RefObject } from "react";

/**
 * Zero-dependency sliding indicator for a tab strip.
 *
 * The indicator is one absolutely positioned element spanning the container; only its
 * `clip-path: inset(...)` moves (GPU-composited, no width/left transitions). When a new
 * tab is picked mid-animation the current animated clip is read back and used as the
 * start frame, so interruptions never jump.
 *
 * @param containerRef  tab strip (position: relative)
 * @param activeKey     value of `data-tab` (or any attribute named by `attr`) on the active child
 */
export function useSlidingIndicator(
  containerRef: RefObject<HTMLElement | null>,
  activeKey: string,
  attr = "data-tab",
  opts: { padX?: number; fullHeight?: boolean; radius?: number } = {}
): RefObject<HTMLSpanElement | null> {
  const padX = opts.padX ?? 4;
  const fullHeight = opts.fullHeight ?? false;
  const radius = opts.radius ?? 2;
  const indicatorRef = useRef<HTMLSpanElement | null>(null);
  const animRef = useRef<Animation | null>(null);
  const firstRef = useRef(true);

  useLayoutEffect(() => {
    const container = containerRef.current;
    const indicator = indicatorRef.current;
    if (!container || !indicator) return;

    const targetClip = (): string | null => {
      const btn = container.querySelector<HTMLElement>(`[${attr}="${CSS.escape(activeKey)}"]`);
      if (!btn) return null;
      const left = btn.offsetLeft + padX;
      const right = Math.max(0, container.clientWidth - (btn.offsetLeft + btn.offsetWidth) + padX);
      const top = fullHeight ? btn.offsetTop : 0;
      const bottom = fullHeight ? Math.max(0, container.clientHeight - (btn.offsetTop + btn.offsetHeight)) : 0;
      return `inset(${top}px ${right}px ${bottom}px ${left}px round ${radius}px)`;
    };

    const place = (animate: boolean) => {
      const to = targetClip();
      if (!to) return;
      const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      const from = getComputedStyle(indicator).clipPath;
      animRef.current?.cancel();
      indicator.style.clipPath = to;
      if (!animate || reduced || !from || from === "none" || from === to || typeof indicator.animate !== "function") {
        return;
      }
      animRef.current = indicator.animate([{ clipPath: from }, { clipPath: to }], {
        duration: 200,
        easing: "cubic-bezier(0.23, 1, 0.32, 1)",
      });
    };

    place(!firstRef.current);
    firstRef.current = false;
    container.classList.add("has-indicator");

    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => place(false)) : null;
    ro?.observe(container);
    return () => ro?.disconnect();
  }, [containerRef, activeKey, attr, padX, fullHeight, radius]);

  return indicatorRef;
}
