import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";

import { TeamChoice } from "./TeamChoice";
import { useChoiceList } from "./useChoiceList";

export interface Choice {
  id: string;
  /** What the search looks in. */
  name: string;
  /** A `TeamRow`, or a `NamedRow` for a choice that isn't a team. */
  row: ReactNode;
  isDisabled?: boolean;
}

interface Props {
  label: string;
  choices: Choice[];
  selectedID: string;
  /** In a drawer, whose title is the label. */
  isDrawer: boolean;
  /** One grey line under the list. */
  note?: string;
  onSelect: (id: string) => void;
}

/** One team, or one other place, to pick: with the arrow keys, and with a
 *  search once there are many. */
export function TeamChoiceList({
  label,
  choices,
  selectedID,
  isDrawer,
  note,
  onSelect,
}: Props) {
  const { listRef, query, setQuery, hasSearch, shown, handleKeyDown } =
    useChoiceList(choices);
  const tabStop = shown.some(({ id }) => id === selectedID)
    ? selectedID
    : shown[0]?.id;

  return (
    <div onKeyDown={handleKeyDown}>
      {isDrawer ? null : (
        <Text variant="small" tone="secondary" className="mx-2 mt-1 mb-2">
          {label}
        </Text>
      )}
      {hasSearch ? (
        <SearchInput
          size="small"
          value={query}
          onChange={setQuery}
          placeholder={`Search ${choices.length} teams`}
          className="mb-2"
        />
      ) : null}
      <div ref={listRef} role="radiogroup" aria-label={label}>
        {shown.map(({ id, row, isDisabled }) => (
          <TeamChoice
            key={id}
            isSelected={id === selectedID}
            isDisabled={isDisabled}
            isDrawer={isDrawer}
            tabIndex={id === tabStop ? 0 : -1}
            onSelect={() => onSelect(id)}
          >
            {row}
          </TeamChoice>
        ))}
      </div>
      <div role="status">
        {shown.length === 0 ? (
          <Text variant="small" tone="secondary" className="mx-2 my-3">
            No team matches that search.
          </Text>
        ) : null}
      </div>
      {note ? (
        <Text variant="small" tone="secondary" className="mx-2 mt-2 mb-1">
          {note}
        </Text>
      ) : null}
    </div>
  );
}
