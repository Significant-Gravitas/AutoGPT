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
  presetId: string;
  preset: LibraryAgentPreset | undefined;
  seed: (preset: LibraryAgentPreset) => void;
};

// Seeds a template's or trigger's form when it opens a preset, not when it
// re-reads one, so unsaved edits survive (#17615).
export function useSeedPresetForm({ presetId, preset, seed }: Args) {
  const queryClient = useQueryClient();
  // What the form was last filled from; a save sends only what differs.
  const seeded = useRef<LibraryAgentPreset | null>(null);
  // `seed` is rebuilt on every render and a save can finish after the view
  // has moved on, so the latest `seed` and preset id are kept here.
  const latestSeed = useRef(seed);
  const activeId = useRef(presetId);

  useEffect(() => {
    latestSeed.current = seed;
    activeId.current = presetId;
  });

  useEffect(() => {
    // While another preset loads, forget the last one, so going back to it
    // shows what is stored.
    if (!preset) {
      seeded.current = null;
      return;
    }
    if (preset.id === seeded.current?.id) return;
    seeded.current = preset;
    latestSeed.current(preset);
  }, [preset]);

  // Caches a save's response at once; the form takes it, and the next save
  // compares against it, only if the view still shows that preset.
  function applySaved(saved: LibraryAgentPreset) {
    queryClient.setQueryData<getV2GetASpecificPresetResponse>(
      getGetV2GetASpecificPresetQueryKey(saved.id),
      (stored) =>
        stored?.status === 200 ? { ...stored, data: saved } : stored,
    );
    if (saved.id !== activeId.current) return;
    if (seeded.current?.id === saved.id) seeded.current = saved;
    latestSeed.current(saved);
  }

  return { applySaved, seededPreset: () => seeded.current };
}
