"use client";

import {
  getGetV2GetASpecificPresetQueryKey,
  type getV2GetASpecificPresetResponse,
} from "@/app/api/__generated__/endpoints/presets/presets";
import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import { getTeamScopedQueryKey } from "@/components/contextual/TeamPicker/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";

type Args = {
  // The preset the view shows now, which may not have loaded yet.
  presetID: string;
  preset: LibraryAgentPreset | undefined;
  seed: (preset: LibraryAgentPreset, source: "load" | "save") => void;
  // The scope the view reads the preset in; the cache key carries it.
  organizationId: string | null;
  teamId: string | null;
};

// Seeds a template's or trigger's form when it opens a preset, not when it
// re-reads one, so unsaved edits survive (#17615). Returns `applySaved`.
export function useSeedPresetForm({
  presetID,
  preset,
  seed,
  organizationId,
  teamId,
}: Args) {
  const queryClient = useQueryClient();
  const seededID = useRef<string | null>(null);
  // `seed` is rebuilt on every render and a save can finish after the view
  // has moved on, so the latest `seed` and preset id are kept here.
  const latestSeed = useRef(seed);
  const activeID = useRef(presetID);

  useEffect(() => {
    latestSeed.current = seed;
    activeID.current = presetID;
  });

  useEffect(() => {
    // While another preset loads, forget the last one, so going back to it
    // shows what is stored.
    if (!preset) {
      seededID.current = null;
      return;
    }
    if (preset.id === seededID.current) return;
    seededID.current = preset.id;
    latestSeed.current(preset, "load");
  }, [preset]);

  // Stores a save's response at once, so the next save compares against it;
  // the form takes it only if it still shows that preset.
  return function applySaved(saved: LibraryAgentPreset) {
    queryClient.setQueryData<getV2GetASpecificPresetResponse>(
      getTeamScopedQueryKey(
        getGetV2GetASpecificPresetQueryKey(saved.id),
        organizationId,
        teamId,
      ),
      (stored) =>
        stored?.status === 200 ? { ...stored, data: saved } : stored,
    );
    if (saved.id === activeID.current) latestSeed.current(saved, "save");
  };
}
