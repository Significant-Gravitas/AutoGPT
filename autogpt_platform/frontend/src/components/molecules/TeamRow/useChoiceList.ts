import { isKey } from "@/lib/keyboard";
import { useEffect, useRef, useState, type KeyboardEvent } from "react";

/** More choices than this get a search field. */
const MOST_WITHOUT_SEARCH = 7;

interface NamedChoice {
  name: string;
}

export function useChoiceList<T extends NamedChoice>(choices: T[]) {
  const listRef = useRef<HTMLDivElement>(null);
  const [query, setQuery] = useState("");
  const wanted = toSearchText(query);

  // Focus starts on the picked row, not in the search field, which would open
  // a phone's keyboard over the list.
  useEffect(() => {
    listRef.current
      ?.querySelector<HTMLElement>('[aria-checked="true"]')
      ?.focus();
  }, []);

  function handleKeyDown(event: KeyboardEvent<HTMLElement>) {
    const rows = [
      ...(listRef.current?.querySelectorAll<HTMLElement>('[role="radio"]') ??
        []),
    ];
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

  return {
    listRef,
    query,
    setQuery,
    hasSearch: choices.length > MOST_WITHOUT_SEARCH,
    shown: wanted
      ? choices.filter(({ name }) => toSearchText(name).includes(wanted))
      : choices,
    handleKeyDown,
  };
}

function toSearchText(text: string) {
  return text.normalize("NFKC").trim().toLocaleLowerCase();
}
