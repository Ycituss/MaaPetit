import { useState } from 'react';

/** Local navigation only. Keep account data, dates and query text out of these keys. */
export function useStatsTab<const T extends string>(
  name: string,
  choices: readonly T[],
  fallback: NoInfer<T>,
): [T, (value: T) => void] {
  const key = `obsyc.stats.v1.${name}`;
  const [active, setActive] = useState<T>(() => {
    try {
      const saved = window.localStorage.getItem(key);
      return choices.find(choice => choice === saved) ?? fallback;
    } catch {
      return fallback;
    }
  });

  return [active, value => {
    if (value === active) return;
    setActive(value);
    try {
      window.localStorage.setItem(key, value);
    } catch {
      // Private browsing and storage quotas must not prevent navigation.
    }
  }];
}
