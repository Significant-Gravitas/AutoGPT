"use client";

import { PlusSignIcon, UnfoldMoreIcon } from "@hugeicons/core-free-icons";

import { OffMenuItem } from "@/app/(platform)/components/PlanLine/OffMenuItem";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";
import type { CredentialsMetaInput } from "@/lib/autogpt-server-api/types";

import { useOrgWork } from "@/services/org-team/useOrgWork";

import { getCredentialDisplayName } from "../helpers";
import { ConnectionGroup, type PickedConnection } from "./ConnectionGroup";
import { MissingConnection } from "./MissingConnection";
import { OwnerMark } from "./OwnerMark";
import {
  isUnreadFor,
  whatFallsShort,
  whoseIs,
  whoseLabel,
  type Offered,
  type RunPlace,
} from "./helpers";

export interface ConnectionPickerProps {
  place: RunPlace;
  provider: string;
  serviceName: string;
  connections: PickedConnection[];
  /** Also the ones that don't allow what is needed. */
  allConnections: Offered[];
  /** What the connection has to allow. */
  scopes: string[] | undefined;
  selected: CredentialsMetaInput | undefined;
  isOptional: boolean;
  onSelect: (id: string) => void;
  onClear: () => void;
  /** Connects one more of the person's own. */
  onAdd: () => void;
  /** Whether others could be given a connection that serves here. */
  isShareable: boolean;
  onConnectFor: (owner: ConnectOwner) => void;
}

const GROUPS = ["yours", "team", "organization", "platform"] as const;

/** Whose connection a run uses for one service: closed, it says whose and
 *  which; open, the choices stand by owner. */
export function ConnectionPicker({
  place,
  provider,
  serviceName,
  connections,
  allConnections,
  scopes,
  selected,
  isOptional,
  onSelect,
  onClear,
  onAdd,
  isShareable,
  onConnectFor,
}: ConnectionPickerProps) {
  // The server connects nothing new once the plan has stopped.
  const { offReason } = useOrgWork(place.orgID);
  const short = whatFallsShort({
    all: allConnections,
    fitting: connections,
    scopes,
    serviceName,
    place,
  });
  // Chosen before, and may be the team's, whose list couldn't be read.
  const unread = isUnreadFor(provider, place) ? selected : undefined;
  if (connections.length === 0 && !unread)
    return (
      <MissingConnection
        place={place}
        provider={provider}
        serviceName={serviceName}
        isOptional={isOptional}
        short={short?.sentence}
        offReason={offReason}
        isShareable={isShareable}
        onAdd={onAdd}
        onConnectFor={onConnectFor}
      />
    );

  const chosen = connections.find(({ id }) => id === selected?.id);
  const name = (connection: PickedConnection) =>
    getCredentialDisplayName(connection, serviceName);
  const unreadName = unread?.title || `${serviceName} account`;
  const connectLabel = connections.some((each) => whoseIs(each) === "yours")
    ? "Connect another of mine"
    : `Connect my own ${serviceName}`;

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-2">
        <IntegrationLogo provider={provider} size={16} />
        <Text variant="small" tone="secondary">
          {serviceName}
          {isOptional ? " (optional)" : null}
        </Text>
      </div>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <button
            type="button"
            aria-label={
              chosen
                ? `${serviceName}: ${whoseLabel(whoseIs(chosen), place)}, ${name(chosen)}`
                : unread
                  ? `${serviceName}: ${unreadName}`
                  : `${serviceName}: none chosen`
            }
            className="flex min-h-11 w-full items-center gap-2 rounded-xl border border-border-base bg-surface px-3 py-2 text-left transition-colors hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
          >
            {chosen ? (
              <>
                <OwnerMark whose={whoseIs(chosen)} place={place} />
                <Text
                  as="span"
                  variant="body"
                  weight="medium"
                  className="min-w-0 flex-1 truncate"
                >
                  {whoseLabel(whoseIs(chosen), place)} · {name(chosen)}
                </Text>
              </>
            ) : (
              <Text
                as="span"
                variant="body"
                tone={unread ? undefined : "secondary"}
                className="min-w-0 flex-1 truncate"
              >
                {unread
                  ? unreadName
                  : isOptional
                    ? "None"
                    : "Choose a connection"}
              </Text>
            )}
            <Icon icon={UnfoldMoreIcon} size={16} tone="muted" />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          align="start"
          className="max-h-96 w-(--radix-dropdown-menu-trigger-width) overflow-y-auto"
        >
          {GROUPS.map((whose) => (
            <ConnectionGroup
              key={whose}
              whose={whose}
              place={place}
              provider={provider}
              serviceName={serviceName}
              connections={connections.filter(
                (each) => whoseIs(each) === whose,
              )}
              chosenID={chosen?.id}
              short={short?.whose === whose ? short.sentence : null}
              onSelect={onSelect}
            />
          ))}
          <DropdownMenuSeparator />
          {isOptional ? (
            <DropdownMenuItem onSelect={onClear}>None</DropdownMenuItem>
          ) : null}
          {offReason ? (
            <OffMenuItem
              label={connectLabel}
              reason={offReason}
              icon={PlusSignIcon}
            />
          ) : (
            <DropdownMenuItem onSelect={onAdd}>
              <span className="flex items-center gap-2">
                <Icon icon={PlusSignIcon} size={16} />
                {connectLabel}
              </span>
            </DropdownMenuItem>
          )}
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}
