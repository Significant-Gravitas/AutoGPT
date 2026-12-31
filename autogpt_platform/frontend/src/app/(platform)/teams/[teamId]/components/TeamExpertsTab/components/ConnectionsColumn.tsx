"use client";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { ConnectServiceDialog } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/ConnectServiceDialog";
import { ConnectionList } from "@/components/contextual/SharedConnections/ConnectionList";
import { ConnectButton } from "@/components/contextual/SharedConnections/ConnectButton";
import {
  whatOneIsFor,
  whoConnects,
} from "@/components/contextual/SharedConnections/helpers";
import { NothingConnected } from "@/components/contextual/SharedConnections/NothingConnected";
import { RemoveConnectionDialog } from "@/components/contextual/SharedConnections/RemoveConnectionDialog";

import { teamInSentence } from "../../../../helpers";
import { CONNECTIONS_ID, connectionsHeading } from "../helpers";
import { useConnectionsColumn } from "../useConnectionsColumn";
import { ColumnHeading } from "./ColumnHeading";
import { RowsSkeleton } from "./RowsSkeleton";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  experts: TeamExpert[];
  areExpertsKnown: boolean;
  // Whether the person chooses what the experts use.
  canChoose: boolean;
}

export function ConnectionsColumn(props: Props) {
  const { orgID, orgName, team, experts, canChoose } = props;
  const column = useConnectionsColumn(props);
  const { ofTeam, ofOrg, canConnect, canConnectOrg, removal } = column;
  const heading = connectionsHeading(team.name);
  const inSentence = teamInSentence(team.name, "the team");

  if (column.isLoading || column.isError)
    return (
      <section
        id={CONNECTIONS_ID}
        aria-label={heading}
        className="flex flex-col gap-3"
      >
        <ColumnHeading title={heading} />
        {column.isLoading ? (
          <RowsSkeleton label="Loading connections" rows={3} />
        ) : (
          <div role="alert" className="flex flex-wrap items-center gap-2">
            <Text variant="body" tone="secondary">
              Couldn&apos;t load {inSentence}&apos;s connections.
            </Text>
            <Button
              variant="link"
              size="inline"
              onClick={() => column.refetch()}
            >
              Try again
            </Button>
          </div>
        )}
      </section>
    );

  return (
    <div id={CONNECTIONS_ID} className="flex scroll-mt-4 flex-col gap-5">
      {column.hasTeamList ? (
        <section aria-label={heading} className="flex flex-col gap-3">
          <ColumnHeading
            title={heading}
            count={ofTeam.length || undefined}
            sentence={
              ofTeam.length === 0
                ? undefined
                : canConnect
                  ? `Everyone in ${inSentence} can use these in their own runs`
                  : "You can use these in your own runs"
            }
          />
          {ofTeam.length === 0 ? (
            <NothingConnected
              name={team.name}
              sentence={
                canConnect
                  ? whatOneIsFor(inSentence, canChoose)
                  : `${whoConnects(team.name, orgName)}, can connect one.`
              }
            >
              {canConnect ? (
                <ConnectButton
                  name={teamInSentence(team.name)}
                  isPrimary
                  stopped={column.stopped}
                  onClick={() => column.setIsConnecting(true)}
                />
              ) : null}
            </NothingConnected>
          ) : (
            <>
              {canConnect && !team.is_default ? (
                <ConnectButton
                  name={teamInSentence(team.name)}
                  stopped={column.stopped}
                  onClick={() => column.setIsConnecting(true)}
                />
              ) : null}
              <ConnectionList
                connections={ofTeam}
                ownerName={inSentence}
                detailOf={(connection) =>
                  column.detailOf(connection, "no expert uses it")
                }
                removeLabel={
                  canConnect
                    ? `Remove for everyone in ${teamInSentence(team.name)}…`
                    : null
                }
                onRemove={column.setRemoval}
              />
            </>
          )}
        </section>
      ) : null}
      {ofOrg.length > 0 || team.is_default ? (
        <section aria-label={`From ${orgName}`} className="flex flex-col gap-3">
          <ColumnHeading
            title={`From ${orgName}`}
            count={column.hasTeamList ? undefined : ofOrg.length || undefined}
            sentence={
              ofOrg.length > 0
                ? `Everyone at ${orgName} can use these`
                : undefined
            }
          />
          {ofOrg.length === 0 ? (
            <NothingConnected
              name={orgName}
              sentence={
                canConnectOrg
                  ? `A connection made for ${orgName} can be used by everyone in it.`
                  : `${orgName}'s owner and admins can connect one.`
              }
            >
              {canConnectOrg ? (
                <ConnectButton
                  name={orgName}
                  isPrimary
                  stopped={column.stopped}
                  onClick={() => column.setIsConnecting(true)}
                />
              ) : null}
            </NothingConnected>
          ) : (
            <>
              {canConnectOrg && team.is_default ? (
                <ConnectButton
                  name={orgName}
                  stopped={column.stopped}
                  onClick={() => column.setIsConnecting(true)}
                />
              ) : null}
              <ConnectionList
                connections={ofOrg}
                ownerName={orgName}
                detailOf={(connection) =>
                  column.detailOf(
                    connection,
                    column.hasTeamList ? "no expert here uses it" : null,
                  )
                }
                removeLabel={
                  canConnectOrg && team.is_default
                    ? `Remove for everyone at ${orgName}…`
                    : null
                }
                onRemove={column.setRemoval}
              />
            </>
          )}
        </section>
      ) : null}
      {canChoose && experts.length > 0 && ofTeam.length + ofOrg.length > 0 ? (
        <Text variant="small" tone="muted">
          An expert uses only the ones chosen for it. Choose them under
          &quot;Connections&quot; in an expert&apos;s menu.
        </Text>
      ) : null}
      {ofTeam.length > 0 && !canConnect ? (
        <Text variant="small" tone="muted">
          {whoConnects(team.name, orgName)}, connect and remove these.
        </Text>
      ) : null}

      {team.is_default && ofOrg.length > 0 && !canConnectOrg ? (
        <Text variant="small" tone="muted">
          {orgName}&apos;s owner and admins connect and remove these.
        </Text>
      ) : null}

      <ConnectServiceDialog
        open={column.isConnecting}
        onOpenChange={column.setIsConnecting}
        askWhose={{ orgID, preset: column.preset }}
      />
      {removal ? (
        <RemoveConnectionDialog
          key={column.removalKey}
          orgID={orgID}
          connection={removal}
          owner={column.ownerOf(removal)}
          users={column.usersOf(removal)}
          unknownUsers={column.unknownUsers}
          kept={column.keptWithout(removal)}
          isOpen={column.isRemovalOpen}
          onClose={column.closeRemoval}
        />
      ) : null}
    </div>
  );
}
