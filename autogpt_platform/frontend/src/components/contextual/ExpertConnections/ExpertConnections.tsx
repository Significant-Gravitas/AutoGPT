"use client";

import { Tick02Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import { teamInSentence } from "@/app/(platform)/teams/helpers";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Switch } from "@/components/atoms/Switch/Switch";
import { Text } from "@/components/atoms/Text/Text";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import { ConnectServiceDialog } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/ConnectServiceDialog";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { ConnectButton } from "@/components/contextual/SharedConnections/ConnectButton";
import { ConnectionRow } from "@/components/contextual/SharedConnections/ConnectionRow";
import {
  accountLine,
  whatOneIsFor,
  whoConnects,
} from "@/components/contextual/SharedConnections/helpers";
import { GetServiceDialog } from "@/components/contextual/SharedConnections/GiveConnection/GetServiceDialog";
import { GiveConnectionDialog } from "@/components/contextual/SharedConnections/GiveConnection/GiveConnectionDialog";
import { NothingConnected } from "@/components/contextual/SharedConnections/NothingConnected";
import { GOOGLE_PROVIDER } from "@/lib/google-access";
import { cn } from "@/lib/utils";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import { MissingParts } from "./MissingParts";
import { MissingService } from "./MissingService";
import {
  thatUse,
  whenItCanComeBack,
  whatRoutinesLost,
  whatWaits,
  whichRoutinesUseIt,
  whoCan,
} from "./helpers";
import { useExpertConnections } from "./useExpertConnections";

const FIRST_SHOWN = 8;

interface Group {
  name: string;
  connections: SharedCredentialMeta[];
}

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  expert: TeamExpert;
  /** Whether the person chooses, or only reads: the server's `can_manage`. */
  canChoose: boolean;
  /** It is open. What fails once it isn't is said in a message. */
  isShown?: boolean;
  /** On the expert's own page, which has more room than the sheet: the rows in
   *  white boxes, and the plan's own line already over the tabs. */
  isOnPage?: boolean;
}

/** What one of a team's experts may use: what its workflows still need, then
 *  the team's connections and the organization's, each with a switch. The
 *  heading is the caller's. */
export function ExpertConnections({
  orgID,
  orgName,
  team,
  expert,
  canChoose,
  isShown = true,
  isOnPage = false,
}: Props) {
  const choice = useExpertConnections({
    orgID,
    team,
    expert,
    canChoose,
    isShown,
  });
  const { ofTeam, ofOrg, missing, canConnect } = choice;
  const { offReason, stoppedPlan } = useOrgWork(orgID);
  // In line with the headings of the page's other tabs.
  const inset = isOnPage ? "mx-1.5" : undefined;
  // The groups that are shown whole, by name.
  const [whole, setWhole] = useState<string[]>([]);
  // The ones whose switch was pressed: they stay where they are.
  const [pressed, setPressed] = useState<string[]>([]);
  const isEmpty = ofTeam.length + ofOrg.length + missing.length === 0;
  const startOfSentence = teamInSentence(team.name, "The team");
  const inSentence = teamInSentence(team.name, "the team");

  const asOwner: ConnectOwner = {
    kind: "team",
    id: team.id,
    name: team.name,
    memberCount: team.member_count,
  };

  const waiting = choice.gaps.flatMap(({ workflows }) => workflows);

  const groups = [
    { name: `${startOfSentence}'s`, connections: ofTeam },
    { name: `${orgName}'s`, connections: ofOrg },
  ]
    .filter(({ connections }) => connections.length > 0)
    .map((group) => ({ ...group, shown: shownOf(group) }));

  return (
    <div className="flex flex-col gap-5">
      <Text
        variant={isOnPage ? "small" : "body"}
        tone={isOnPage ? "muted" : "secondary"}
        className={inset}
      >
        {expert.name} works with {inSentence}&apos;s and {orgName}&apos;s
        connections, never with {canChoose ? "anyone's own" : "yours"}.
      </Text>
      {choice.isLoading ? (
        <LoadingRows />
      ) : choice.isError ? (
        <div
          role="alert"
          className={cn("flex flex-wrap items-center gap-2", inset)}
        >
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
              mark={`${expert.name} needs it`}
              sentence={`${startOfSentence} has none. ${
                canConnect || stoppedPlan
                  ? whatWaits(thatUse(expert.workflows, provider), "it")
                  : whoCan(choice.adminNames, "connect it")
              }`}
              isWide={isOnPage}
            >
              {canConnect ? (
                <ConnectButton
                  name={teamInSentence(team.name)}
                  isPrimary
                  stopped={choice.stoppedFor(provider)}
                  onClick={() => choice.connect(provider)}
                  hint={isOnPage ? offReason : null}
                />
              ) : null}
            </MissingService>
          ))}
          {choice.gaps.map((gap) => (
            <MissingParts
              key={gap.connectionID}
              expert={expert}
              gap={gap}
              connectionName={nameGoogle(gap.connectionID)}
              teamName={inSentence}
              canConnect={canConnect}
              isStopped={stoppedPlan !== null}
              adminNames={choice.adminNames}
            />
          ))}
          {isEmpty ? (
            <NothingConnected
              name={team.name}
              sentence={
                canConnect || stoppedPlan
                  ? whatOneIsFor(inSentence, canChoose)
                  : `${whoConnects(team.name, orgName)}, can connect one.`
              }
            >
              {canConnect ? (
                <ConnectButton
                  name={teamInSentence(team.name)}
                  isPrimary
                  stopped={choice.stoppedFor(null)}
                  onClick={() => choice.connect(null)}
                  hint={isOnPage ? offReason : null}
                />
              ) : null}
            </NothingConnected>
          ) : null}
          {groups.map(({ name, connections, shown }) => (
            <section key={name} aria-label={name}>
              <Text
                as="h3"
                variant="small"
                weight="medium"
                tone="secondary"
                className={inset}
              >
                {name}
              </Text>
              <ul
                className={cn(
                  "divide-y divide-separator",
                  isOnPage
                    ? "mt-1.5 rounded-2xl bg-surface smooth-shadow-ring-sm"
                    : "-mx-3",
                )}
              >
                {shown.map((connection) => (
                  <ConnectionRow
                    key={connection.id}
                    connection={connection}
                    detail={accountLine(connection, waiting)}
                    note={whichRoutinesUseIt(choice.routinesOf(connection))}
                    mark={
                      choice.needs(connection) && !choice.isUsed(connection) ? (
                        <Badge variant="warning" size="small">
                          {expert.name} needs it
                        </Badge>
                      ) : null
                    }
                  >
                    {canChoose ? (
                      <ReadOnlyReasonTooltip
                        reason={
                          isOnPage && !choice.isUsed(connection)
                            ? offReason
                            : null
                        }
                      >
                        <Switch
                          aria-label={switchLabel(connection)}
                          checked={choice.isUsed(connection)}
                          disabled={
                            choice.isSwitching(connection) ||
                            (choice.stoppedSwitching !== null &&
                              !choice.isUsed(connection))
                          }
                          onCheckedChange={(isOn) => {
                            setPressed((ids) => [
                              ...new Set([...ids, connection.id]),
                            ]);
                            void choice.handleSwitch(connection, isOn);
                          }}
                        />
                      </ReadOnlyReasonTooltip>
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
              {shown.length < connections.length ? (
                <Button
                  variant="link-quiet"
                  size="inline"
                  tone="secondary"
                  className={cn("mt-2", inset)}
                  onClick={() => setWhole((names) => [...names, name])}
                >
                  Show all {connections.length}
                </Button>
              ) : null}
            </section>
          ))}
          {canChoose && groups.length > 0 ? (
            <Text variant="small" tone="muted" className={inset}>
              Turning one off changes {expert.name} only
              {choice.mayHaveRoutines ? ", routines included" : ""}.{" "}
              {ofTeam.length > 0 ? startOfSentence : orgName} keeps the
              connection.
              {choice.mayHaveRoutines
                ? " A routine doesn't get it back when it is turned on again."
                : null}
              {isOnPage && stoppedPlan
                ? ` ${whenItCanComeBack(stoppedPlan.state, orgName)}`
                : null}
            </Text>
          ) : null}
          <div
            role="status"
            className={cn("flex flex-col gap-1 empty:hidden", inset)}
          >
            {choice.lost.map(({ connectionID, service, titles }) => (
              <div key={connectionID} ref={reveal} className="scroll-mb-24">
                <Text variant="small" tone="warning-strong">
                  {whatRoutinesLost({
                    expertName: expert.name,
                    titles,
                    service,
                    isBack: choice.isUsedByID(connectionID),
                  })}
                </Text>
              </div>
            ))}
          </div>
          {canChoose &&
          groups.length > 0 &&
          choice.stoppedSwitching &&
          !isOnPage ? (
            <Text variant="small" tone="muted">
              {choice.stoppedSwitching}
            </Text>
          ) : null}
          {choice.failures.map((failure) => (
            <div
              key={failure}
              role="alert"
              ref={reveal}
              className={cn("scroll-mb-24", inset)}
            >
              <Text variant="body" tone="error-strong">
                {failure}
              </Text>
            </div>
          ))}
        </>
      )}
      <ConnectServiceDialog
        open={choice.step === "connect"}
        onOpenChange={(open) => choice.setStep(open ? "connect" : null)}
        initialProviderId={choice.wantedProvider}
        askWhose={{ orgID, preset: asOwner, isForOthers: true }}
        onGiven={(credential, owner) =>
          void choice.handleConnected(credential, owner)
        }
      />
      {choice.wantedProvider ? (
        <GetServiceDialog
          provider={choice.wantedProvider}
          team={asOwner}
          own={choice.mine}
          stopped={choice.stoppedGetting}
          isOpen={choice.step === "get"}
          onClose={() => choice.setStep(null)}
          onGive={choice.giveOwn}
          onConnect={() => choice.setStep("connect")}
        />
      ) : null}
      {choice.own ? (
        <GiveConnectionDialog
          key={choice.openings}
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

  // Eight at first, and what it uses or needs wherever it stands.
  function shownOf({ name, connections }: Group) {
    return whole.includes(name)
      ? connections
      : connections.filter(
          (connection, index) =>
            index < FIRST_SHOWN ||
            pressed.includes(connection.id) ||
            choice.isUsed(connection) ||
            choice.needs(connection),
        );
  }

  // "Design's Google", or "Design's Google (pm@acme.com)" among several.
  function nameGoogle(connectionID: string) {
    const google = [...ofTeam, ...ofOrg].filter(
      ({ provider }) => provider === GOOGLE_PROVIDER,
    );
    const connection = google.find(({ id }) => id === connectionID);
    const owner = connection?.team_id ? startOfSentence : orgName;
    const account = google.length > 1 ? connection?.username : null;
    return `${owner}'s Google${account ? ` (${account})` : ""}`;
  }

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
