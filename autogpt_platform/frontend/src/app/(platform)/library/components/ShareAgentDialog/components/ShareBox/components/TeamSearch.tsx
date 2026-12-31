"use client";

import { useRef, useState } from "react";

import { Text } from "@/components/atoms/Text/Text";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import { formatTeamSize } from "@/components/molecules/TeamRow/helpers";
import { TeamRow } from "@/components/molecules/TeamRow/TeamRow";
import { useMountEffect } from "@/hooks/useMountEffect";
import type { Team } from "@/services/org-team/store";

interface Props {
  teams: Team[];
  organizationName: string;
  onPick: (teamId: string) => void;
}

export function TeamSearch({ teams, organizationName, onPick }: Props) {
  const [query, setQuery] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const wanted = query.trim().toLowerCase();
  const found = teams
    .filter((team) => team.name.toLowerCase().includes(wanted))
    .sort((a, b) => a.name.localeCompare(b.name));

  useMountEffect(() => input.current?.focus());

  return (
    <div className="flex flex-col gap-2">
      <SearchInput
        ref={input}
        value={query}
        onChange={setQuery}
        placeholder="Search teams"
      />
      {found.length === 0 ? (
        <div className="py-2">
          <Text variant="small" tone="muted" role="status">
            No team matches “{query.trim()}”.
          </Text>
        </div>
      ) : (
        <ul className="flex max-h-96 flex-col divide-y divide-separator overflow-y-auto">
          {found.map((team) => (
            <li key={team.id}>
              <button
                type="button"
                onClick={() => onPick(team.id)}
                className="flex min-h-12 w-full items-center px-1 py-1.5 text-left transition-colors hover:bg-surface-hover focus-visible:ring-1 focus-visible:ring-focus focus-visible:outline-none focus-visible:ring-inset"
              >
                <TeamRow
                  team={team}
                  detail={formatTeamSize(team, organizationName)}
                />
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
