"use client";

import {
  getGetV2GetASpecificPresetQueryKey,
  type getV2GetASpecificPresetResponse,
} from "@/app/api/__generated__/endpoints/presets/presets";
import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";

type Args = {
  // The preset the view shows now, which may not have loaded yet.
  presetID: string;
  preset: LibraryAgentPreset | undefined;
  // Whether each schema the seed reads has arrived. A stored date is read as
  // the day the form shows only once its schema is here, so a schema that
  // arrives after the preset seeds the form again.
  schemasLoaded: readonly boolean[];
  seed: (preset: LibraryAgentPreset) => void;
};

// Copies a stored preset into a template's or trigger's form when the form
// opens, when it opens a different preset, and when a schema it reads
// arrives. A re-read of the same preset, such as a background refetch when
// the window regains focus, leaves unsaved edits alone (#17615).
//
// Returns `applySaved`, for a save's response.
export function useSeedPresetForm({
  presetID,
  preset,
  schemasLoaded,
  seed,
}: Args) {
  const queryClient = useQueryClient();
  const seededKey = useRef<string | null>(null);
  // `seed` is rebuilt on every render and a save can finish after the view
  // has moved on, so the latest `seed` and preset id are kept here.
  const latestSeed = useRef(seed);
  const activeID = useRef(presetID);
  const key = preset
    ? [preset.id, ...schemasLoaded.map(Number)].join(":")
    : null;

  useEffect(() => {
    latestSeed.current = seed;
    activeID.current = presetID;
  });

  useEffect(() => {
    // While another preset loads, forget the last one, so going back to it
    // shows what is stored. A re-read keeps `preset` set, so it never lands
    // here.
    if (!preset) {
      seededKey.current = null;
      return;
    }
    if (key === null || key === seededKey.current) return;
    seededKey.current = key;
    latestSeed.current(preset);
  }, [key, preset]);

  // The saved preset becomes the stored one at once, so a schema arriving
  // before the refetch, or a second save, compares against what was saved
  // rather than what was read before it. The form takes it only if it still
  // shows that preset.
  return function applySaved(saved: LibraryAgentPreset) {
    queryClient.setQueryData<getV2GetASpecificPresetResponse>(
      getGetV2GetASpecificPresetQueryKey(saved.id),
      (stored) =>
        stored?.status === 200 ? { ...stored, data: saved } : stored,
    );
    if (saved.id === activeID.current) latestSeed.current(saved);
  };
}
