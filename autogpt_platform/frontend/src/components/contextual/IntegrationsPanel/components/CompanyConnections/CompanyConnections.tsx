"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ConnectButton } from "@/components/contextual/SharedConnections/ConnectButton";
import { ConnectionList } from "@/components/contextual/SharedConnections/ConnectionList";
import {
  accountLine,
  whatIsKept,
} from "@/components/contextual/SharedConnections/helpers";
import { NothingConnected } from "@/components/contextual/SharedConnections/NothingConnected";
import { RemoveConnectionDialog } from "@/components/contextual/SharedConnections/RemoveConnectionDialog";
import type { Org } from "@/services/org-team/store";

import { ConnectServiceDialog } from "../ConnectServiceDialog/ConnectServiceDialog";
import { SectionHeading } from "./SectionHeading";
import { TeamConnectionsRow } from "./TeamConnectionsRow";
import { useCompanyConnections } from "./useCompanyConnections";

interface Props {
  company: Org;
}

/** Under the person's own list: what everyone in the organization can use,
 *  and where each of their teams keeps its own. */
export function CompanyConnections({ company }: Props) {
  const { id: orgID, name } = company;
  const list = useCompanyConnections(company);
  const { connections, canConnect, teams, removal } = list;

  return (
    <div className="flex flex-col gap-8 pt-2 pb-2">
      <section aria-label={`${name}'s`} className="flex flex-col gap-3">
        <SectionHeading
          title={`${name}'s`}
          count={connections.length}
          sentence={`Everyone at ${name} can use these`}
        >
          {canConnect && connections.length > 0 ? (
            <div className="flex flex-col gap-1 sm:items-end">
              <ConnectButton
                name={name}
                stopped={list.stopped}
                hint={list.offReason}
                onClick={() => list.setIsConnecting(true)}
              />
            </div>
          ) : null}
        </SectionHeading>
        {list.isLoading ? (
          <div role="status" aria-label={`Loading ${name}'s connections`}>
            <Skeleton className="h-16 rounded-2xl" />
          </div>
        ) : list.isError ? (
          <div role="alert" className="flex flex-wrap items-center gap-2">
            <Text variant="body" tone="secondary">
              Couldn&apos;t load {name}&apos;s connections.
            </Text>
            <Button variant="link" size="inline" onClick={() => list.refetch()}>
              Try again
            </Button>
          </div>
        ) : connections.length === 0 ? (
          <NothingConnected
            name={name}
            sentence={`A connection made for ${name} can be used by everyone in it.`}
          >
            {canConnect ? (
              <ConnectButton
                name={name}
                isPrimary
                stopped={list.stopped}
                hint={list.offReason}
                onClick={() => list.setIsConnecting(true)}
              />
            ) : null}
          </NothingConnected>
        ) : (
          <ConnectionList
            connections={connections}
            ownerName={name}
            detailOf={accountLine}
            removeLabel={canConnect ? `Remove for everyone at ${name}…` : null}
            onRemove={list.remove}
          />
        )}
        {!canConnect && list.whoCan ? (
          <Text variant="small" tone="muted">
            {list.whoCan} connect and remove these.
          </Text>
        ) : null}
      </section>

      {teams.length > 0 ? (
        <section aria-label="Team connections" className="flex flex-col gap-3">
          <SectionHeading
            title="Team connections"
            count={teams.length}
            sentence="On each team's own page"
          />
          <ul className="divide-y divide-separator overflow-hidden rounded-2xl bg-surface smooth-shadow-ring-sm">
            {teams.map((team) => (
              <TeamConnectionsRow key={team.id} orgID={orgID} team={team} />
            ))}
          </ul>
        </section>
      ) : null}

      <ConnectServiceDialog
        open={list.isConnecting}
        onOpenChange={list.setIsConnecting}
        askWhose={{
          orgID,
          preset: {
            kind: "organization",
            id: orgID,
            name,
            memberCount: company.memberCount,
          },
        }}
      />
      {removal ? (
        <RemoveConnectionDialog
          key={list.removalKey}
          orgID={orgID}
          connection={removal}
          owner={{
            kind: "organization",
            name,
            memberCount: company.memberCount,
          }}
          users={null}
          unknownUsers={[]}
          kept={whatIsKept({
            own: [],
            shared: connections.filter(({ id }) => id !== removal.id),
            orgName: name,
          })}
          isOpen={list.isRemovalOpen}
          onClose={list.closeRemoval}
        />
      ) : null}
    </div>
  );
}
