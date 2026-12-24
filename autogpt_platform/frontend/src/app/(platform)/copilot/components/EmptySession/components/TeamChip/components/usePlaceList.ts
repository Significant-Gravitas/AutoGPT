import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { flushSync } from "react-dom";
import { useStableCallback } from "@/hooks/useStableCallback";
import { isKey } from "@/lib/keyboard";
import type { ChatPlaces } from "../../../chatPlace";
import { getVisibleTeams } from "../helpers";

interface Args {
  places: ChatPlaces;
  onClosed: () => void;
}

export function usePlaceList({ places, onClosed }: Args) {
  const listRef = useRef<HTMLDivElement>(null);
  const [query, setQuery] = useState("");
  const [showsAll, setShowsAll] = useState(false);
  const teams = getVisibleTeams(places, query, showsAll);
  const handleClosed = useStableCallback(onClosed);

  // Focus starts on the picked row. Radix leaves focus that is already inside
  // the content alone, so the search field never opens a phone's keyboard.
  useEffect(() => {
    const list = listRef.current;
    list?.querySelector<HTMLElement>('[aria-checked="true"]')?.focus();
    return handleClosed;
  }, [handleClosed]);

  function getRows() {
    return [
      ...(listRef.current?.querySelectorAll<HTMLElement>(
        "[data-place-option]",
      ) ?? []),
    ];
  }

  function handleKeyDown(event: KeyboardEvent<HTMLElement>) {
    const rows = getRows();
    const current = rows.findIndex((row) => row === event.target);
    const isInSearch = event.target instanceof HTMLInputElement;
    let next: number;
    if (isKey(event, "ArrowDown")) next = (current + 1) % rows.length;
    else if (isInSearch) return;
    else if (isKey(event, "ArrowUp"))
      next = current > 0 ? current - 1 : rows.length - 1;
    else if (isKey(event, "Home")) next = 0;
    else if (isKey(event, "End")) next = rows.length - 1;
    else return;
    event.preventDefault();
    rows[next]?.focus();
  }

  // The button goes away with the click, so focus moves to the first team it
  // brought in.
  function handleShowAll() {
    const listedBefore = new Set(teams.map((team) => team.teamID));
    flushSync(() => setShowsAll(true));
    const first = places.teams.findIndex(
      (team) => !listedBefore.has(team.teamID),
    );
    getRows()[first]?.focus();
  }

  return { listRef, query, setQuery, teams, handleKeyDown, handleShowAll };
}
