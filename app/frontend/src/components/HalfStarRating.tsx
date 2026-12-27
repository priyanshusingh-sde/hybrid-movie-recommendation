import { Star } from "lucide-react";

interface HalfStarRatingProps {
  value: number | null;
  onChange: (rating: number) => void;
  movieTitle: string;
  size?: "sm" | "md";
  disabled?: boolean;
}

const HALF_STEPS = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5];

/**
 * Keyboard-accessible half-star rating selector (0.5 to 5.0 in 0.5 increments).
 * Renders 5 star visuals with distinct left-half (x.5) and right-half (x.0) hit targets
 * plus accessible aria-labels for screen readers and keyboard navigation.
 */
export function HalfStarRating({
  value,
  onChange,
  movieTitle,
  size = "md",
  disabled = false,
}: HalfStarRatingProps) {
  const starCls = size === "sm" ? "h-4 w-4" : "h-5 w-5";

  return (
    <div
      role="radiogroup"
      aria-label={`Rate ${movieTitle} from 0.5 to 5 stars`}
      className="inline-flex items-center gap-0.5"
    >
      {[1, 2, 3, 4, 5].map((star) => {
        const halfVal = star - 0.5;
        const fullVal = star;
        const isHalfFilled = value !== null && value >= halfVal && value < fullVal;
        const isFullFilled = value !== null && value >= fullVal;

        return (
          <div key={star} className="relative inline-flex items-center">
            {/* Visual star */}
            <span aria-hidden="true" className="relative block">
              <Star className={`${starCls} text-slate-600`} strokeWidth={1.75} />
              {(isHalfFilled || isFullFilled) && (
                <span
                  className="absolute inset-0 overflow-hidden"
                  style={{ width: isFullFilled ? "100%" : "50%" }}
                >
                  <Star className={`${starCls} fill-amber-400 text-amber-400`} strokeWidth={1.75} />
                </span>
              )}
            </span>

            {/* Left half button (x.5) */}
            <button
              type="button"
              role="radio"
              aria-checked={value === halfVal}
              aria-label={`Rate ${movieTitle} ${halfVal} stars`}
              disabled={disabled}
              onClick={() => onChange(halfVal)}
              onKeyDown={(e) => {
                if (e.key === "ArrowRight" || e.key === "ArrowUp") {
                  e.preventDefault();
                  const next = HALF_STEPS[Math.min(HALF_STEPS.length - 1, HALF_STEPS.indexOf(halfVal) + 1)];
                  onChange(next);
                } else if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
                  e.preventDefault();
                  const prev = HALF_STEPS[Math.max(0, HALF_STEPS.indexOf(halfVal) - 1)];
                  onChange(prev);
                }
              }}
              className="absolute inset-y-0 left-0 w-1/2 cursor-pointer rounded-l focus-visible:z-20 disabled:cursor-not-allowed"
            />
            {/* Right half button (x.0) */}
            <button
              type="button"
              role="radio"
              aria-checked={value === fullVal}
              aria-label={`Rate ${movieTitle} ${fullVal} stars`}
              disabled={disabled}
              onClick={() => onChange(fullVal)}
              onKeyDown={(e) => {
                if (e.key === "ArrowRight" || e.key === "ArrowUp") {
                  e.preventDefault();
                  const next = HALF_STEPS[Math.min(HALF_STEPS.length - 1, HALF_STEPS.indexOf(fullVal) + 1)];
                  onChange(next);
                } else if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
                  e.preventDefault();
                  const prev = HALF_STEPS[Math.max(0, HALF_STEPS.indexOf(fullVal) - 1)];
                  onChange(prev);
                }
              }}
              className="absolute inset-y-0 right-0 w-1/2 cursor-pointer rounded-r focus-visible:z-20 disabled:cursor-not-allowed"
            />
          </div>
        );
      })}
      {value !== null && (
        <span className="ml-1.5 text-xs font-semibold tabular-nums text-amber-300" aria-live="polite">
          {value.toFixed(1)}
        </span>
      )}
    </div>
  );
}
