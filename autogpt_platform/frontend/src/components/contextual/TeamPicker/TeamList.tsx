import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import { formatTeamSize } from "@/components/molecules/TeamRow/helpers";
import { TeamChoice } from "@/components/molecules/TeamRow/TeamChoice";
import { NamedRow, TeamRow } from "@/components/molecules/TeamRow/TeamRow";
import { OrganizationTile } from "./PlaceTile";
import { hasManyTeams } from "./listedTeams";
import type { Team } from "@/services/org-team/store";
import { useTeamList } from "./useTeamList";

export interface TeamListProps {
  title: string;
  teams: Team[];
  /** Null is the organization itself. */
  selectedId: string | null;
  organizationName: string;
  /** The grey line of a last row for the organization itself; none without. */
  organizationDetail?: string;
  onSelect: (teamId: string | null) => void;
  /** Under the title in a drawer. */
  note?: string;
  /** Under the list in a menu. */
  footer?: ReactNode;
  /** The list has left the screen, its closing animation over. */
  onClosed?: () => void;
}

interface Props extends TeamListProps {
  /** A drawer names itself, so its title is not repeated here. */
  isDrawer: boolean;
}

export function TeamList({
  title,
  teams: allTeams,
  selectedId,
  organizationName,
  organizationDetail,
  onSelect,
  note,
  footer,
  onClosed,
  isDrawer,
}: Props) {
  const { listRef, query, setQuery, teams, handleKeyDown, handleShowAll } =
    useTeamList({ teams: allTeams, selectedId, onClosed });
  const teamCount = allTeams.length;
  const isSearching = query.trim() !== "";
  const hasOrganization = organizationDetail !== undefined && !isSearching;
  const isListed =
    teams.some((team) => team.id === selectedId) ||
    (hasOrganization && selectedId === null);
  const tabStopId = isListed ? selectedId : teams[0]?.id;

  return (
    <div onKeyDown={handleKeyDown}>
      {!isDrawer ? (
        <Text variant="small" tone="secondary" className="mx-2 mt-1 mb-2">
          {title}
        </Text>
      ) : note ? (
        <Text variant="small" tone="secondary" className="mb-3">
          {note}
        </Text>
      ) : null}
      {hasManyTeams(allTeams) && (
        <SearchInput
          size="small"
          value={query}
          onChange={setQuery}
          placeholder={`Search ${teamCount} teams`}
          className="mb-2"
        />
      )}
      <div ref={listRef} role="radiogroup" aria-label={title}>
        {teams.map((team) => (
          <TeamChoice
            key={team.id}
            isSelected={team.id === selectedId}
            isDrawer={isDrawer}
            tabIndex={team.id === tabStopId ? 0 : -1}
            data-place-option
            onSelect={() => onSelect(team.id)}
          >
            <TeamRow
              team={team}
              detail={formatTeamSize(team, organizationName)}
            />
          </TeamChoice>
        ))}
        <div role="status">
          {teams.length === 0 && (
            <Text variant="small" tone="secondary" className="mx-2 my-3">
              No team matches that search.
            </Text>
          )}
        </div>
        {!isSearching && teams.length < teamCount && (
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
        {hasOrganization && (
          <div className="mt-2 border-t border-separator pt-2">
            <TeamChoice
              isSelected={selectedId === null}
              isDrawer={isDrawer}
              tabIndex={tabStopId === null ? 0 : -1}
              data-place-option
              onSelect={() => onSelect(null)}
            >
              <NamedRow
                mark={<OrganizationTile name={organizationName} />}
                name={organizationName}
                detail={organizationDetail}
              />
            </TeamChoice>
          </div>
        )}
      </div>
      {!isDrawer && footer}
    </div>
  );
}
