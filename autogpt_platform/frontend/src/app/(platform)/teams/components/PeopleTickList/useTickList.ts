"use client";

import { useEffect, useRef, useState } from "react";

import { matchPeople, personName } from "../../people";

interface Person {
  user_id: string;
  name?: string | null;
  email: string;
}

interface Args<T extends Person> {
  people: T[];
  // The ticked people's user IDs, in the order they were ticked.
  ticked: string[];
  onChange: (ticked: string[]) => void;
}

/** The search, the order and the focus of a list of people to tick: the ticked
 *  ones on top, then by name. It knows nothing of how a row looks. */
export function useTickList<T extends Person>({
  people,
  ticked,
  onChange,
}: Args<T>) {
  const [query, setQuery] = useState("");
  const listRef = useRef<HTMLUListElement>(null);
  const lastTicked = useRef<string | null>(null);

  // A ticked row moves to the top, and a moved element loses the focus.
  useEffect(() => {
    if (!lastTicked.current) return;
    listRef.current
      ?.querySelector<HTMLElement>(`#${CSS.escape(lastTicked.current)}`)
      ?.focus({ preventScroll: true });
    lastTicked.current = null;
  }, [ticked]);

  const byName = [...people].sort((a, b) =>
    personName(a).localeCompare(personName(b)),
  );
  const onTop = ticked.flatMap((id) =>
    byName.filter((person) => person.user_id === id),
  );

  return {
    query,
    setQuery,
    listRef,
    shown: matchPeople(
      [...onTop, ...byName.filter((person) => !onTop.includes(person))],
      query,
    ),
    toggle: (userID: string) => {
      lastTicked.current = tickID(userID);
      onChange(
        ticked.includes(userID)
          ? ticked.filter((id) => id !== userID)
          : [...ticked, userID],
      );
    },
  };
}

/** The id of a person's tick box, which `useTickList` gives the focus back to. */
export function tickID(userID: string) {
  return `tick-${userID}`;
}
