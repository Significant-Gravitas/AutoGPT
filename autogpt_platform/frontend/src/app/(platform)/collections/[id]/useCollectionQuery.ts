import { useListCollectionViews } from "@/app/api/__generated__/endpoints/collections/collections";
import type { CollectionView } from "@/app/api/__generated__/models/collectionView";
import type { ViewSpec } from "@/app/api/__generated__/models/viewSpec";
import { okData } from "@/app/api/helpers";
import { useState } from "react";

export const ALL_ROWS: ViewSpec = {
  name: "All rows",
  kind: "table",
  conditions: [],
  sort: null,
  hidden: [],
};

/** What the collection page shows: all rows, or a saved view, as changed since. */
export function useCollectionQuery(collectionID: string) {
  const listed = useListCollectionViews(collectionID, {
    query: { retry: false, select: okData },
  });
  const views = listed.data ?? [];
  const [spec, setSpec] = useState<ViewSpec>(ALL_ROWS);
  const [viewID, setViewID] = useState<string | null>(null);
  const saved = views.find((view) => view.id === viewID) ?? null;

  function open(view: CollectionView | null) {
    setViewID(view?.id ?? null);
    setSpec(view ? specOf(view) : ALL_ROWS);
  }

  return {
    views,
    spec,
    view: saved,
    changed: !sameSpec(spec, saved ? specOf(saved) : ALL_ROWS),
    // Another view or other filters start the table over; a sort or a hidden field doesn't.
    key: JSON.stringify([spec.name, spec.conditions ?? []]),
    update: (change: Partial<ViewSpec>) =>
      setSpec((current) => ({ ...current, ...change })),
    open,
  };
}

export function specOf(view: CollectionView): ViewSpec {
  const { id: _id, ...spec } = view;
  return spec;
}

function sameSpec(a: ViewSpec, b: ViewSpec) {
  const shape = (s: ViewSpec) =>
    JSON.stringify({
      kind: s.kind ?? "table",
      conditions: s.conditions ?? [],
      sort: s.sort ?? null,
      hidden: s.hidden ?? [],
      group_by: s.group_by ?? null,
      value: s.value ?? "count",
      value_field: s.value_field ?? null,
      bucket: s.bucket ?? "week",
    });
  return shape(a) === shape(b);
}
