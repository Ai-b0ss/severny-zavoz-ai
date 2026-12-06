import { useId } from "react";

/**
 * Product mark of «Северный завоз AI»: a north-pointing bow (compass needle / icebreaker stem)
 * over a river channel, white on the brand gradient #0062FF → #00AAE6 inside a rounded 32×32 tile.
 */
export function BrandMark({ size = 32, className = "" }: { size?: number; className?: string }) {
  const gid = `bm-${useId().replace(/:/g, "")}`;
  return (
    <svg
      className={`brand-mark ${className}`}
      width={size}
      height={size}
      viewBox="0 0 32 32"
      role="img"
      aria-label="Северный завоз AI"
      xmlns="http://www.w3.org/2000/svg"
    >
      <defs>
        <linearGradient id={`${gid}-bg`} x1="4" y1="2" x2="28" y2="30" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#0062FF" />
          <stop offset="1" stopColor="#00AAE6" />
        </linearGradient>
        <linearGradient id={`${gid}-bow`} x1="16" y1="5" x2="16" y2="19" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#FFFFFF" />
          <stop offset="1" stopColor="#FFFFFF" stopOpacity="0.82" />
        </linearGradient>
      </defs>
      <rect x="0.5" y="0.5" width="31" height="31" rx="8" fill={`url(#${gid}-bg)`} />
      <rect x="0.5" y="0.5" width="31" height="31" rx="8" fill="none" stroke="#FFFFFF" strokeOpacity="0.28" />
      {/* North bow: a split needle — the lit half and the shaded half read as a hull in perspective */}
      <path d="M16 5.5 L22.2 18.6 L16 15.6 Z" fill={`url(#${gid}-bow)`} />
      <path d="M16 5.5 L9.8 18.6 L16 15.6 Z" fill="#FFFFFF" fillOpacity="0.62" />
      {/* River channel under the bow */}
      <path
        d="M7.5 23.2 C10.4 21.1 12.6 25.3 16 23.2 S21.6 21.1 24.5 23.2"
        fill="none"
        stroke="#FFFFFF"
        strokeWidth="1.7"
        strokeLinecap="round"
      />
      <path
        d="M10.5 26.6 C12.4 25.4 13.9 27.6 16 26.6 S19.6 25.4 21.5 26.6"
        fill="none"
        stroke="#FFFFFF"
        strokeOpacity="0.55"
        strokeWidth="1.3"
        strokeLinecap="round"
      />
    </svg>
  );
}
