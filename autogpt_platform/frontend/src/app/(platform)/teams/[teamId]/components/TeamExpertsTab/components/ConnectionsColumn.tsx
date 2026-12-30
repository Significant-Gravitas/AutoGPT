"use client";

import { useState } from "react";

import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { ConnectionRow } from "@/components/contextual/SharedConnections/ConnectionRow";
import {
  accountLine,
  whoUsesIt,
} from "@/components/contextual/SharedConnections/helpers";
import { useTeamConnections } from "@/components/contextual/SharedConnections/useTeamConnections";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";

import { teamInSentence } from "../../../../helpers";
import { CONNECTIONS_ID, connectionsHeading } from "../helpers";
import { ColumnHeading } from "./ColumnHeading";
import { NothingConnected } from "./NothingConnected";

const FIRST_SHOWN = 8;

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  experts: TeamExpert[];
  areExpertsKnown: boolean;
}

export function ConnectionsColumn({
  orgID,
  orgName,
  team,
  experts,
  areExpertsKnown,
}: Props) {
  const [search, setSearch] = useState("");
  const [isExpanded, setIsExpanded] = useState(false);
  const { ofTeam, ofOrg, usersOf, isLoading, isError, refetch } =
    useTeamConnections({ orgID, teamID: team.id, experts });
  const canConnect = Boolean(team.is_team_admin);
  const heading = connectionsHeading(team.name);
  const hasTeamList = !team.is_default || ofTeam.length > 0;

  function detailOf(connection: SharedCredentialMeta, nobody: string) {
    const users = areExpertsKnown ? usersOf(connection) : null;
    return users
      ? `${accountLine(connection)} · ${whoUsesIt(users, nobody)}`
      : accountLine(connection);
  }

  if (isLoading || isError)
    return (
      <section
        id={CONNECTIONS_ID}
        aria-label={heading}
        className="flex flex-col gap-3"
      >
        <ColumnHeading title={heading} />
        {isLoading ? (
          <div role="status" aria-label="Loading connections">
            <Skeleton className="h-48 w-full rounded-2xl" />
          </div>
        ) : (
          <div role="alert" className="flex flex-wrap items-center gap-2">
            <Text variant="body" tone="secondary">
              We couldn&apos;t load {team.name}&apos;s connections.
            </Text>
            <Button variant="link" size="inline" onClick={() => refetch()}>
              Try again
            </Button>
          </div>
        )}
      </section>
    );

  const wanted = search.trim().toLowerCase();
  const found = ofTeam.filter((connection) =>
    `${serviceName(connection)} ${accountLine(connection)}`
      .toLowerCase()
      .includes(wanted),
  );
  const shown =
    isExpanded || wanted !== "" ? found : found.slice(0, FIRST_SHOWN);

  return (
    <div id={CONNECTIONS_ID} className="flex scroll-mt-4 flex-col gap-5">
      {hasTeamList ? (
        <section aria-label={heading} className="flex flex-col gap-3">
          <ColumnHeading
            title={heading}
            count={ofTeam.length || undefined}
            sentence={
              ofTeam.length === 0
                ? undefined
                : canConnect
                  ? `Everyone in ${teamInSentence(team.name, "the team")} can use these in their own runs`
                  : "You can use these in your own runs"
            }
          />
          {ofTeam.length > FIRST_SHOWN ? (
            <SearchInput
              size="small"
              value={search}
              onChange={setSearch}
              placeholder={`Search ${ofTeam.length} connections`}
            />
          ) : null}
          {ofTeam.length === 0 ? (
            <NothingConnected
              name={team.name}
              sentence={
                canConnect
                  ? `A connection made for ${teamInSentence(team.name, "the team")} can be used by everyone in it, and by the experts you choose.`
                  : `${teamInSentence(team.name, "The team")}'s team admins can connect one.`
              }
            />
          ) : shown.length === 0 ? (
            <Text variant="body" tone="secondary">
              Nothing in {teamInSentence(team.name, "the team")} matches “
              {search.trim()}”.
            </Text>
          ) : (
            <div className="rounded-2xl bg-surface smooth-shadow-ring-sm">
              <ul className="divide-y divide-separator">
                {shown.map((connection) => (
                  <ConnectionRow
                    key={connection.id}
                    connection={connection}
                    detail={detailOf(connection, "no expert uses it")}
                  />
                ))}
              </ul>
              {shown.length < found.length ? (
                <div className="border-t border-separator px-4 py-3">
                  <Button
                    variant="link-quiet"
                    size="inline"
                    tone="secondary"
                    onClick={() => setIsExpanded(true)}
                  >
                    Show all {found.length}
                  </Button>
                </div>
              ) : null}
            </div>
          )}
        </section>
      ) : null}
      {ofOrg.length > 0 ? (
        <section aria-label={`From ${orgName}`} className="flex flex-col gap-3">
          <ColumnHeading
            title={`From ${orgName}`}
            count={hasTeamList ? undefined : ofOrg.length}
            sentence={`Everyone at ${orgName} can use these`}
          />
          <ul className="divide-y divide-separator rounded-2xl bg-surface smooth-shadow-ring-sm">
            {ofOrg.map((connection) => (
              <ConnectionRow
                key={connection.id}
                connection={connection}
                detail={
                  hasTeamList
                    ? detailOf(connection, "no expert here uses it")
                    : accountLine(connection)
                }
              />
            ))}
          </ul>
        </section>
      ) : hasTeamList ? null : (
        <NothingConnected
          name={orgName}
          sentence={`A connection made for ${orgName} can be used by everyone in it.`}
        />
      )}
      {ofTeam.length > 0 && !canConnect ? (
        <Text variant="small" tone="muted">
          {teamInSentence(team.name, "The team")}&apos;s team admins connect and
          remove these.
        </Text>
      ) : null}
    </div>
  );
}
