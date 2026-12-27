import { useCallback, useRef, useState } from "react";

export interface ToastState {
  msg: string;
  undo?: () => Promise<void>;
}

/**
 * Shared transient toast notification hook with optional async Undo callback.
 * Clears previous dismiss timers so rapid actions never hide a newer toast early.
 */
export function useToast(timeoutMs = 6000) {
  const [toast, setToast] = useState<ToastState | null>(null);
  const timerRef = useRef<number | null>(null);

  const dismissToast = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    setToast(null);
  }, []);

  const showToast = useCallback(
    (msg: string, undo?: () => Promise<void>) => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
      setToast({ msg, undo });
      timerRef.current = window.setTimeout(() => {
        setToast(null);
        timerRef.current = null;
      }, timeoutMs);
    },
    [timeoutMs]
  );

  return { toast, showToast, dismissToast };
}
