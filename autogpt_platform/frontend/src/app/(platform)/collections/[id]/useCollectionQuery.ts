import { useListCollectionViews } from "@/app/api/__generated__/endpoints/collections/collections";
import type { CollectionView } from "@/app/api/__generated__/models/collectionView";
import type { ViewSpec } from "@/app/api/__generated__/models/viewSpec";
import { okData } from "@/app/api/helpers";
import { useSearchParams } from "next/navigation";
import { useState } from "react";
import { conditionsFromParam } from "../rowsHref";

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
  const filter = useSearchParams().get("filter");
  const [spec, setSpec] = useState<ViewSpec>(() => fromFilter(filter));
  const [viewID, setViewID] = useState<string | null>(null);
  const [applied, setApplied] = useState(filter);
  const saved = views.find((view) => view.id === viewID) ?? null;

  // A number on this page's own chart or board links back here with new chips.
  if (filter !== applied) {
    setApplied(filter);
    setViewID(null);
    setSpec(fromFilter(filter));
  }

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

function fromFilter(filter: string | null): ViewSpec {
  const conditions = conditionsFromParam(filter);
  return conditions.length ? { ...ALL_ROWS, conditions } : ALL_ROWS;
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
