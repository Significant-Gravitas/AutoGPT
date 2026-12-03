"use client";

import { useEffect, useRef } from "react";

type Args<TPreset extends { id: string }> = {
  preset: TPreset | undefined;
  // Whether each schema the seed reads has arrived. A stored date is read as
  // the day the form shows only once its schema is here, so a schema that
  // arrives after the preset seeds the form again.
  schemasLoaded: readonly boolean[];
  seed: (preset: TPreset) => void;
};

// Copies a stored preset into a template's or trigger's form when the form
// opens, when it opens a different preset, and when a schema it reads
// arrives. A re-read of the same preset, such as a background refetch when
// the window regains focus, leaves unsaved edits alone (#17615).
//
// Returns `reseed`, for a save: the form then takes what was stored.
export function useSeedPresetForm<TPreset extends { id: string }>({
  preset,
  schemasLoaded,
  seed,
}: Args<TPreset>) {
  const seededKey = useRef<string | null>(null);
  // `seed` is rebuilt on every render; the form needs it only when `key`
  // changes, so the latest one is kept here instead of in the effect's deps.
  const latestSeed = useRef(seed);
  const key = preset
    ? [preset.id, ...schemasLoaded.map(Number)].join(":")
    : null;

  useEffect(() => {
    latestSeed.current = seed;
  });

  useEffect(() => {
    if (!preset || key === null || key === seededKey.current) return;
    seededKey.current = key;
    latestSeed.current(preset);
  }, [key, preset]);

  return function reseed(saved: TPreset) {
    seed(saved);
  };
}
