"use client";

import { Tick02Icon } from "@hugeicons/core-free-icons";

import { firstName } from "@/app/(platform)/teams/people";
import { teamInSentence } from "@/app/(platform)/teams/helpers";
import { useTeamRights } from "@/app/(platform)/teams/useTeamRights";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { okData } from "@/app/api/helpers";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Switch } from "@/components/atoms/Switch/Switch";
import { Text } from "@/components/atoms/Text/Text";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import { ConnectServiceDialog } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/ConnectServiceDialog";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { ConnectButton } from "@/components/contextual/SharedConnections/ConnectButton";
import { ConnectionRow } from "@/components/contextual/SharedConnections/ConnectionRow";
import {
  accountLine,
  whoConnects,
} from "@/components/contextual/SharedConnections/helpers";
import { GetServiceDialog } from "@/components/contextual/SharedConnections/GiveConnection/GetServiceDialog";
import { GiveConnectionDialog } from "@/components/contextual/SharedConnections/GiveConnection/GiveConnectionDialog";
import { NothingConnected } from "@/components/contextual/SharedConnections/NothingConnected";

import { MissingService } from "./MissingService";
import { whatWaits, whoCan } from "./helpers";
import { useExpertConnections } from "./useExpertConnections";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  expert: TeamExpert;
  /** Whether the person chooses, or only reads: the server's `can_manage`. */
  canChoose: boolean;
}

/** What one of a team's experts may use: what its workflows still need, then
 *  the team's connections and the organization's, each with a switch. The
 *  heading is the caller's. */
export function ExpertConnections(props: Props) {
  const { orgID, orgName, team, expert, canChoose } = props;
  const choice = useExpertConnections(props);
  const canConnect = useTeamRights(orgID).canChange(team);
  const { data: members } = useGetV2ListWorkspaceMembers(orgID, team.id, {
    query: { select: okData, enabled: !canConnect },
  });
  const { ofTeam, ofOrg, missing } = choice;
  const isEmpty = ofTeam.length + ofOrg.length + missing.length === 0;
  const startOfSentence = teamInSentence(team.name, "The team");
  const inSentence = teamInSentence(team.name, "the team");

  const asOwner: ConnectOwner = {
    kind: "team",
    id: team.id,
    name: team.name,
    memberCount: team.member_count,
  };

  const groups = [
    { name: `${startOfSentence}'s`, connections: ofTeam },
    { name: `${orgName}'s`, connections: ofOrg },
  ].filter(({ connections }) => connections.length > 0);

  return (
    <div className="flex flex-col gap-5">
      <Text variant="body" tone="secondary">
        {expert.name} works with {inSentence}&apos;s and {orgName}&apos;s
        connections, never with {canChoose ? "anyone's own" : "yours"}.
      </Text>
      {choice.isLoading ? (
        <LoadingRows />
      ) : choice.isError ? (
        <div role="alert" className="flex flex-wrap items-center gap-2">
          <Text variant="body" tone="secondary">
            Couldn&apos;t load what {expert.name} can use.
          </Text>
          <Button variant="link" size="inline" onClick={choice.retry}>
            Try again
          </Button>
        </div>
      ) : (
        <>
          {missing.map((provider) => (
            <MissingService
              key={provider}
              provider={provider}
              expertName={expert.name}
              sentence={`${startOfSentence} has none. ${
                canConnect
                  ? whatWaits(expert.workflows, provider)
                  : whoCan(
                      (members ?? [])
                        .filter((member) => member.is_admin)
                        .map(firstName),
                      "connect it",
                    )
              }`}
            >
              {canConnect ? (
                <ConnectButton
                  name={teamInSentence(team.name)}
                  isPrimary
                  stopped={choice.stopped}
                  onClick={() => choice.connect(provider)}
                />
              ) : null}
            </MissingService>
          ))}
          {isEmpty ? (
            <NothingConnected
              name={team.name}
              sentence={
                canConnect
                  ? `A connection made for ${inSentence} can be used by everyone in it, and by the experts you choose.`
                  : `${whoConnects(team.name, orgName)}, can connect one.`
              }
            >
              {canConnect ? (
                <ConnectButton
                  name={teamInSentence(team.name)}
                  isPrimary
                  stopped={choice.stopped}
                  onClick={() => choice.connect(null)}
                />
              ) : null}
            </NothingConnected>
          ) : null}
          {groups.map(({ name, connections }) => (
            <section key={name} aria-label={name}>
              <Text as="h3" variant="small" weight="medium" tone="secondary">
                {name}
              </Text>
              <ul className="-mx-3 divide-y divide-separator">
                {connections.map((connection) => (
                  <ConnectionRow
                    key={connection.id}
                    connection={connection}
                    detail={accountLine(connection)}
                    mark={
                      choice.needs(connection) && !choice.isUsed(connection) ? (
                        <Badge variant="warning" size="small">
                          {expert.name} needs it
                        </Badge>
                      ) : null
                    }
                  >
                    {canChoose ? (
                      <Switch
                        aria-label={switchLabel(connection)}
                        checked={choice.isUsed(connection)}
                        disabled={
                          choice.isSwitching(connection) ||
                          (choice.planEnded !== null &&
                            !choice.isUsed(connection))
                        }
                        onCheckedChange={(isOn) =>
                          void choice.handleSwitch(connection, isOn)
                        }
                      />
                    ) : choice.isUsed(connection) ? (
                      <Icon
                        icon={Tick02Icon}
                        size={18}
                        role="img"
                        aria-label={`${expert.name} uses it`}
                      />
                    ) : (
                      <Text as="span" variant="small" tone="muted">
                        Not used
                      </Text>
                    )}
                  </ConnectionRow>
                ))}
              </ul>
            </section>
          ))}
          {canChoose && groups.length > 0 ? (
            <Text variant="small" tone="muted">
              Turning one off changes {expert.name} only.{" "}
              {ofTeam.length > 0 ? startOfSentence : orgName} keeps the
              connection.
            </Text>
          ) : null}
          {canChoose && groups.length > 0 && choice.planEnded ? (
            <Text variant="small" tone="muted">
              {choice.planEnded}, so nothing new can be turned on until
              it&apos;s renewed. Turning one off still works.
            </Text>
          ) : null}
          {choice.failure ? (
            <div role="alert" ref={reveal} className="scroll-mb-24">
              <Text variant="body" tone="error-strong">
                {choice.failure}
              </Text>
            </div>
          ) : null}
        </>
      )}
      <ConnectServiceDialog
        open={choice.step === "connect"}
        onOpenChange={(open) => choice.setStep(open ? "connect" : null)}
        initialProviderId={choice.wantedProvider}
        askWhose={{ orgID, preset: asOwner, isForOthers: true }}
        onGiven={(connection, owner) =>
          void choice.handleConnected(connection, owner)
        }
      />
      {choice.wantedProvider ? (
        <GetServiceDialog
          provider={choice.wantedProvider}
          team={asOwner}
          own={choice.mine}
          isOpen={choice.step === "get"}
          onClose={() => choice.setStep(null)}
          onGive={choice.giveOwn}
          onConnect={() => choice.setStep("connect")}
        />
      ) : null}
      {choice.own ? (
        <GiveConnectionDialog
          key={choice.own.id}
          orgID={orgID}
          connection={choice.own}
          preset={asOwner}
          expertName={canChoose ? expert.name : undefined}
          isOpen={choice.step === "give"}
          onClose={() => choice.setStep(null)}
          onGiven={(connection, owner) =>
            void choice.handleConnected(connection, owner)
          }
          onSignInInstead={() => choice.setStep("connect")}
        />
      ) : null}
    </div>
  );

  function switchLabel(connection: SharedCredentialMeta) {
    return `${expert.name} can use ${serviceName(connection)}, ${accountLine(connection)}`;
  }
}

// The sheet's button would cover it on a phone.
function reveal(element: HTMLElement | null) {
  element?.scrollIntoView?.({ block: "nearest" });
}

function LoadingRows() {
  return (
    <div
      role="status"
      aria-label="Loading connections"
      className="flex flex-col gap-4"
    >
      {[0, 1, 2].map((row) => (
        <div key={row} className="flex items-center gap-3">
          <Skeleton className="size-9 shrink-0 rounded-lg" />
          <div className="flex flex-1 flex-col gap-2">
            <Skeleton className="h-3.5 w-28 rounded-pill" />
            <Skeleton className="h-3 w-44 max-w-full rounded-pill" />
          </div>
        </div>
      ))}
    </div>
  );
}
