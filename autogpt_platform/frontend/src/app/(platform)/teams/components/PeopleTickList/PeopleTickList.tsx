"use client";

import { useEffect, useRef, useState } from "react";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { Text } from "@/components/atoms/Text/Text";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";

import { matchPeople, personName } from "../../people";
import { PersonInitials } from "../PersonInitials/PersonInitials";

interface Props {
  orgName: string;
  people: OrgMemberResponse[];
  // The ticked people's user IDs, in the order they were ticked.
  ticked: string[];
  onChange: (ticked: string[]) => void;
  // Those the server didn't take, marked beside their name.
  failed?: string[];
  disabled?: boolean;
}

/** People of the organization to tick, the ticked ones on top. */
export function PeopleTickList({
  orgName,
  people,
  ticked,
  onChange,
  failed = [],
  disabled,
}: Props) {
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
  const shown = matchPeople(
    [...onTop, ...byName.filter((person) => !onTop.includes(person))],
    query,
  );

  function toggle(userID: string) {
    lastTicked.current = tickID(userID);
    onChange(
      ticked.includes(userID)
        ? ticked.filter((id) => id !== userID)
        : [...ticked, userID],
    );
  }

  return (
    <div className="flex flex-col gap-3">
      <SearchInput
        size="small"
        value={query}
        onChange={setQuery}
        placeholder={`Search people at ${orgName}`}
        aria-label={`Search people at ${orgName}`}
      />
      {shown.length ? (
        <ul
          ref={listRef}
          className="flex max-h-[19.5rem] flex-col divide-y divide-separator overflow-y-auto lg:max-h-[25rem]"
        >
          {shown.map((person) => {
            const id = tickID(person.user_id);
            return (
              <li key={person.user_id}>
                <label
                  htmlFor={id}
                  className="flex cursor-pointer items-center gap-3 px-1 py-2"
                >
                  <PersonInitials person={person} size="compact" />
                  <span className="flex min-w-0 flex-1 flex-col">
                    <Text
                      as="span"
                      variant="body"
                      weight="medium"
                      className="truncate"
                    >
                      {personName(person)}
                    </Text>
                    <Text
                      as="span"
                      variant="small"
                      tone="muted"
                      className="truncate"
                    >
                      {person.email}
                    </Text>
                  </span>
                  {failed.includes(person.user_id) ? (
                    <Text
                      as="span"
                      variant="small"
                      tone="error-strong"
                      className="shrink-0"
                    >
                      Couldn&apos;t add
                    </Text>
                  ) : null}
                  <Checkbox
                    id={id}
                    aria-label={personName(person)}
                    checked={ticked.includes(person.user_id)}
                    disabled={disabled}
                    onCheckedChange={() => toggle(person.user_id)}
                  />
                </label>
              </li>
            );
          })}
        </ul>
      ) : (
        <Text variant="body" tone="secondary">
          Nobody at {orgName} matches &ldquo;{query.trim()}&rdquo;. Someone new
          needs an invitation first.
        </Text>
      )}
    </div>
  );
}

function tickID(userID: string) {
  return `tick-${userID}`;
}
