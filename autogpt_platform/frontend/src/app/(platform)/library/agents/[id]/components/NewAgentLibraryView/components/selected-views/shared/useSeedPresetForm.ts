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

const formFields = ["name", "description", "inputs", "credentials"] as const;
type FormField = (typeof formFields)[number];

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
  const unconfirmed = useRef(new Map<FormField, unknown[]>());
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
    if (preset.id === seeded.current?.id) {
      // A read can confirm a write even when its response was lost. Only
      // advance fields we submitted, leaving edits from other tabs alone.
      for (const [key, values] of unconfirmed.current) {
        const match = values.findLastIndex((value) =>
          isEqual(value, preset[key]),
        );
        if (match < 0) continue;
        seeded.current = { ...seeded.current, [key]: preset[key] };
        // A later retry may still be outstanding.
        values.splice(0, match + 1);
        if (!values.length) unconfirmed.current.delete(key);
      }
      return;
    }
    resetBaseline(preset);
    latestSeed.current(preset, "load");
  }, [preset]);

  // Record the attempt before sending it. A refetch can finish before
  // the error callback, and a failed retry need not replace the first write.
  function rememberSave(data: LibraryAgentPresetUpdatable) {
    for (const key of formFields) {
      const value = data[key];
      if (value === undefined) continue;
      const values = unconfirmed.current.get(key) ?? [];
      if (!isEqual(values.at(-1), value)) values.push(value);
      unconfirmed.current.set(key, values);
    }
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
    rememberSave,
    resetBaseline,
    seededPreset: () => seeded.current,
  };
}
