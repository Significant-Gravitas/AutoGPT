"use client";

import {
  getGetV2GetASpecificPresetQueryKey,
  type getV2GetASpecificPresetResponse,
} from "@/app/api/__generated__/endpoints/presets/presets";
import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import type { LibraryAgentPresetUpdatable } from "@/app/api/__generated__/models/libraryAgentPresetUpdatable";
import { getTeamScopedQueryKey } from "@/components/contextual/TeamPicker/helpers";
import { ApiError } from "@/lib/api-error";
import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";

type Args = {
  // The preset the view shows now, which may not have loaded yet.
  presetId: string;
  preset: LibraryAgentPreset | undefined;
  seed: (preset: LibraryAgentPreset, source: "load" | "save") => void;
  // The scope the view reads the preset in; the cache key carries it.
  organizationId: string | null;
  teamId: string | null;
};

type FormField = keyof LibraryAgentPresetUpdatable;

// Seeds a template's or trigger's form when it opens a preset, not when it
// re-reads one, so unsaved edits survive (#17615).
export function useSeedPresetForm({
  presetId,
  preset,
  seed,
  organizationId,
  teamId,
}: Args) {
  const queryClient = useQueryClient();
  const seeded = useRef<LibraryAgentPreset | null>(null);
  const unconfirmed = useRef(new Set<FormField>());
  // `seed` is rebuilt on every render and a save can finish after the view
  // has moved on, so the latest `seed` and preset id are kept here.
  const latestSeed = useRef(seed);
  const activeId = useRef(presetId);

  useEffect(() => {
    latestSeed.current = seed;
    activeId.current = presetId;
  });

  function resetBaseline(preset: LibraryAgentPreset) {
    unconfirmed.current.clear();
    seeded.current = preset;
  }

  useEffect(() => {
    // While another preset loads, forget the last one, so going back to it
    // shows what is stored.
    if (!preset) {
      unconfirmed.current.clear();
      seeded.current = null;
      return;
    }
    if (preset.id === seeded.current?.id) return;
    resetBaseline(preset);
    latestSeed.current(preset, "load");
  }, [preset]);

  // A rejected request did not write anything. A lost response might have,
  // so keep the submitted fields until a save succeeds or the form reloads.
  function onSaveError(
    error: unknown,
    { presetId, data }: { presetId: string; data: LibraryAgentPresetUpdatable },
  ) {
    if (presetId !== seeded.current?.id) return;
    if (error instanceof ApiError && error.status >= 400 && error.status < 500)
      return;
    for (const key of [
      "name",
      "description",
      "inputs",
      "credentials",
    ] as const) {
      if (data[key] !== undefined) unconfirmed.current.add(key);
    }
  }

  // A stale read can match the form even when an undo never reached the server.
  function needsRetry(key: FormField) {
    return unconfirmed.current.has(key);
  }

  // Stores a save's response at once, so the next save compares against it;
  // the form takes it only if it still shows that preset.
  function applySaved(saved: LibraryAgentPreset) {
    queryClient.setQueryData<getV2GetASpecificPresetResponse>(
      getTeamScopedQueryKey(
        getGetV2GetASpecificPresetQueryKey(saved.id),
        organizationId,
        teamId,
      ),
      (stored) =>
        stored?.status === 200 ? { ...stored, data: saved } : stored,
    );
    if (saved.id !== activeId.current) return;
    if (seeded.current?.id === saved.id) resetBaseline(saved);
    latestSeed.current(saved, "save");
  }

  return {
    applySaved,
    onSaveError,
    needsRetry,
    resetBaseline,
    seededPreset: () => seeded.current,
  };
}
