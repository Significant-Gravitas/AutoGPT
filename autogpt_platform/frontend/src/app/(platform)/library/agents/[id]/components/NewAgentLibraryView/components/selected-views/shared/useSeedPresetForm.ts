"use client";

import {
  getGetV2GetASpecificPresetQueryKey,
  type getV2GetASpecificPresetResponse,
} from "@/app/api/__generated__/endpoints/presets/presets";
import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import type { LibraryAgentPresetUpdatable } from "@/app/api/__generated__/models/libraryAgentPresetUpdatable";
import { getTeamScopedQueryKey } from "@/components/contextual/TeamPicker/helpers";
import { useQueryClient } from "@tanstack/react-query";
import isEqual from "lodash/isEqual";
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

function confirmedFields(
  base: LibraryAgentPreset,
  attempted: LibraryAgentPresetUpdatable,
  current: LibraryAgentPreset,
) {
  const result = { ...base };
  const pending = { ...attempted };
  for (const key of ["name", "description", "inputs", "credentials"] as const) {
    if (attempted[key] !== undefined && isEqual(attempted[key], current[key])) {
      Object.assign(result, { [key]: current[key] });
      delete pending[key];
    }
  }
  return { result, pending: Object.keys(pending).length ? pending : null };
}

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
  const unconfirmed = useRef<LibraryAgentPresetUpdatable | null>(null);
  // `seed` is rebuilt on every render and a save can finish after the view
  // has moved on, so the latest `seed` and preset id are kept here.
  const latestSeed = useRef(seed);
  const activeId = useRef(presetId);

  useEffect(() => {
    latestSeed.current = seed;
    activeId.current = presetId;
  });

  function resetBaseline(preset: LibraryAgentPreset) {
    unconfirmed.current = null;
    seeded.current = preset;
  }

  useEffect(() => {
    // While another preset loads, forget the last one, so going back to it
    // shows what is stored.
    if (!preset) {
      unconfirmed.current = null;
      seeded.current = null;
      return;
    }
    if (preset.id === seeded.current?.id) {
      // A failed request may have reached the server. Advance only the
      // fields a read confirms. An earlier read can arrive after the save.
      if (unconfirmed.current) {
        const { result, pending } = confirmedFields(
          seeded.current,
          unconfirmed.current,
          preset,
        );
        seeded.current = result;
        unconfirmed.current = pending;
      }
      return;
    }
    resetBaseline(preset);
    latestSeed.current(preset, "load");
  }, [preset]);

  function rememberFailedSave(id: string, data: LibraryAgentPresetUpdatable) {
    if (id === seeded.current?.id) unconfirmed.current = data;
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
    rememberFailedSave,
    resetBaseline,
    seededPreset: () => seeded.current,
  };
}
