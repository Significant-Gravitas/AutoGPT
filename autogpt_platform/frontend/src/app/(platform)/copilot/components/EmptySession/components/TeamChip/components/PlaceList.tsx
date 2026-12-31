import { ArrowRight01Icon, ViewOffSlashIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import { formatTeamSize } from "@/components/molecules/TeamRow/helpers";
import { TeamChoice } from "@/components/molecules/TeamRow/TeamChoice";
import { TeamRow } from "@/components/molecules/TeamRow/TeamRow";
import type { Team } from "@/services/org-team/store";
import type { ChatPlaces } from "../../../chatPlace";
import { hasManyTeams } from "../helpers";
import { usePlaceList } from "./usePlaceList";

const PRIVACY_NOTE = "Only you see the chat, wherever it starts.";

interface Props {
  label: string;
  places: ChatPlaces;
  /** A drawer names itself, so its title is not repeated here. */
  isDrawer: boolean;
  onSelect: (teamID: string) => void;
  /** The list has left the screen, its closing animation over. */
  onClosed: () => void;
}

export function PlaceList({
  label,
  places,
  isDrawer,
  onSelect,
  onClosed,
}: Props) {
  const { listRef, query, setQuery, teams, handleKeyDown, handleShowAll } =
    usePlaceList({ places, onClosed });
  const { selected } = places;
  const teamCount = places.teams.length;
  const tabStop = teams.includes(selected) ? selected : teams[0];

  function renderRow(team: Team) {
    return (
      <TeamChoice
        key={team.id}
        isSelected={team.id === selected.id}
        isDrawer={isDrawer}
        tabIndex={team === tabStop ? 0 : -1}
        data-place-option
        onSelect={() => onSelect(team.id)}
      >
        <TeamRow
          team={team}
          detail={formatTeamSize(team, places.organizationName)}
        />
      </TeamChoice>
    );
  }

  return (
    <div onKeyDown={handleKeyDown}>
      {isDrawer ? (
        <Text variant="small" tone="secondary" className="mb-3">
          {PRIVACY_NOTE}
        </Text>
      ) : (
        <Text variant="small" tone="secondary" className="mx-2 mt-1 mb-2">
          {label}
        </Text>
      )}
      {hasManyTeams(places.teams) && (
        <SearchInput
          size="small"
          value={query}
          onChange={setQuery}
          placeholder={`Search ${teamCount} teams`}
          className="mb-2"
        />
      )}
      <div ref={listRef} role="radiogroup" aria-label={label}>
        {teams.map(renderRow)}
        <div role="status">
          {teams.length === 0 && (
            <Text variant="small" tone="secondary" className="mx-2 my-3">
              No team matches that search.
            </Text>
          )}
        </div>
        {!query.trim() && teams.length < teamCount && (
          <button
            type="button"
            data-place-option
            onClick={handleShowAll}
            className="flex min-h-10 w-full items-center justify-between rounded-lg px-2 transition-colors outline-none hover:bg-surface-hover focus-visible:bg-surface-hover focus-visible:ring-1 focus-visible:ring-focus focus-visible:ring-inset"
          >
            <Text as="span" variant="body" weight="medium" tone="primary">
              All {teamCount} teams
            </Text>
            <Icon icon={ArrowRight01Icon} size={16} tone="secondary" />
          </button>
        )}
      </div>
      {!isDrawer && (
        <div className="mt-2 flex items-center gap-1.5 border-t border-separator px-2 pt-2 pb-1">
          <Icon icon={ViewOffSlashIcon} size={14} tone="secondary" />
          <Text variant="small" tone="secondary">
            {PRIVACY_NOTE}
          </Text>
        </div>
      )}
    </div>
  );
}
