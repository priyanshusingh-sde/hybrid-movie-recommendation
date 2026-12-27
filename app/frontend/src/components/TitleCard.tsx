interface TitleCardProps {
  movieId: number;
  title: string;
  year?: number | null;
  genres?: string[];
  badge?: string;
  compact?: boolean;
}

const GENRE_PALETTES: Record<string, [string, string, string]> = {
  "Sci-Fi": ["#0ea5e9", "#312e81", "#0f172a"],
  Action: ["#f97316", "#7c2d12", "#1c1917"],
  Adventure: ["#14b8a6", "#115e59", "#0f172a"],
  Drama: ["#a855f7", "#581c87", "#0f172a"],
  Comedy: ["#f59e0b", "#92400e", "#1c1917"],
  Thriller: ["#ef4444", "#7f1d1d", "#090d16"],
  Crime: ["#64748b", "#1e293b", "#090d16"],
  Romance: ["#ec4899", "#831843", "#1a0c18"],
  Horror: ["#dc2626", "#450a0a", "#050507"],
  Animation: ["#22c55e", "#14532d", "#0a160f"],
  Fantasy: ["#8b5cf6", "#3b0764", "#0f0a1d"],
  Mystery: ["#6366f1", "#1e1b4b", "#090d16"],
  Documentary: ["#06b6d4", "#155e75", "#081218"],
  War: ["#78716c", "#292524", "#0c0a09"],
  Western: ["#d97706", "#78350f", "#181008"],
  "Film-Noir": ["#94a3b8", "#334155", "#020617"],
  Musical: ["#f472b6", "#701a75", "#140814"],
  Children: ["#34d399", "#065f46", "#051911"],
  IMAX: ["#38bdf8", "#1e3a8a", "#060d1c"],
};

function hashSeed(n: number): number {
  let x = (n * 2654435761) >>> 0;
  x ^= x >>> 16;
  return x >>> 0;
}

function initials(title: string): string {
  const words = title
    .replace(/\([^)]*\)/g, "")
    .trim()
    .split(/\s+/)
    .filter((w) => w.length > 0 && !["the", "a", "an", "of", "and"].includes(w.toLowerCase()));
  if (words.length === 0) return title.slice(0, 2).toUpperCase();
  if (words.length === 1) return words[0].slice(0, 2).toUpperCase();
  return (words[0][0] + words[1][0]).toUpperCase();
}

/**
 * Deterministic generated movie title card (SVG + CSS).
 * Intentionally avoids TMDb posters or any external image URLs.
 */
export function TitleCard({ movieId, title, year, genres = [], badge, compact = false }: TitleCardProps) {
  const primaryGenre = genres[0] ?? "Film";
  const [accent, mid, deep] = GENRE_PALETTES[primaryGenre] ?? ["#6366f1", "#1e1b4b", "#090d16"];
  const seed = hashSeed(movieId);
  const cx1 = 18 + (seed % 64);
  const cy1 = 16 + ((seed >> 6) % 45);
  const r1 = 34 + ((seed >> 12) % 28);
  const angle = (seed % 180) - 90;
  const mono = initials(title);
  const altText = `Generated title card for ${title}${year ? ` (${year})` : ""}${genres.length ? `, genres: ${genres.join(", ")}` : ""}`;

  return (
    <div
      role="img"
      aria-label={altText}
      className={`title-card-poster relative overflow-hidden rounded-xl border border-white/10 select-none ${
        compact ? "aspect-[2/3]" : "aspect-[2/3]"
      }`}
      style={{ background: `linear-gradient(155deg, ${mid} 0%, ${deep} 68%, #05070e 100%)` }}
    >
      <svg
        aria-hidden="true"
        viewBox="0 0 200 300"
        className="absolute inset-0 h-full w-full opacity-55"
        preserveAspectRatio="xMidYMid slice"
      >
        <defs>
          <radialGradient id={`g-${movieId}`} cx="50%" cy="50%" r="60%">
            <stop offset="0%" stopColor={accent} stopOpacity="0.65" />
            <stop offset="100%" stopColor={deep} stopOpacity="0" />
          </radialGradient>
        </defs>
        <circle cx={cx1 * 2} cy={cy1 * 3} r={r1 * 2.1} fill={`url(#g-${movieId})`} />
        <g transform={`rotate(${angle} 100 150)`} stroke={accent} strokeOpacity="0.22" strokeWidth="1" fill="none">
          <rect x="28" y="65" width="144" height="170" rx="18" />
          <circle cx="100" cy="150" r="56" />
          <line x1="20" y1="150" x2="180" y2="150" />
        </g>
      </svg>

      {/* Monogram watermark */}
      <span
        aria-hidden="true"
        className="absolute top-3 right-3 text-4xl font-black tracking-tighter text-white/10"
      >
        {mono}
      </span>

      {/* Top badge */}
      <div className="relative z-10 flex items-center justify-between gap-2 p-3">
        <span
          className="rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-white/95"
          style={{ backgroundColor: `${accent}44`, border: `1px solid ${accent}66` }}
        >
          {primaryGenre}
        </span>
        {badge && (
          <span className="rounded-full bg-slate-950/75 px-2 py-0.5 text-[10px] font-semibold text-emerald-300 ring-1 ring-emerald-400/30">
            {badge}
          </span>
        )}
      </div>

      {/* Bottom typography */}
      <div className="absolute inset-x-0 bottom-0 z-10 bg-gradient-to-t from-slate-950 via-slate-950/85 to-transparent p-3 pt-12">
        <p className={`font-bold leading-snug text-white line-clamp-3 ${compact ? "text-xs" : "text-sm"}`}>
          {title.replace(/\s*\(\d{4}\)\s*$/, "")}
        </p>
        {year && (
          <p className="mt-1 text-[11px] font-medium tracking-wide text-slate-300/90">
            {year}
          </p>
        )}
      </div>
    </div>
  );
}
