"use client";

import {
  PlusSignIcon,
  Tick02Icon,
  UnfoldMoreIcon,
} from "@hugeicons/core-free-icons";

import { teamInSentence } from "@/app/(platform)/teams/helpers";
import { firstName } from "@/app/(platform)/teams/people";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";
import type {
  CredentialsMetaInput,
  CredentialsMetaResponse,
} from "@/lib/autogpt-server-api/types";

import { getCredentialDisplayName } from "../helpers";
import { MissingConnection } from "./MissingConnection";
import { OwnerMark } from "./OwnerMark";
import {
  whatFallsShort,
  whoseIs,
  whoseLabel,
  type Offered,
  type RunPlace,
} from "./helpers";
import { useWhoConnects } from "./useWhoConnects";

interface PickedConnection
  extends Pick<
    CredentialsMetaResponse,
    "id" | "title" | "username" | "is_system" | "owner_type"
  > {
  type: string;
}

interface Props {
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
}: Props) {
  const short = whatFallsShort({
    all: allConnections,
    fitting: connections,
    scopes,
    serviceName,
    place,
  });
  if (connections.length === 0)
    return (
      <MissingConnection
        place={place}
        provider={provider}
        serviceName={serviceName}
        isOptional={isOptional}
        short={short?.sentence}
        onAdd={onAdd}
      />
    );

  const chosen = connections.find(({ id }) => id === selected?.id);
  const name = (connection: PickedConnection) =>
    getCredentialDisplayName(connection, serviceName);
  const hasOwn = connections.some((each) => whoseIs(each) === "yours");
  const hasTeams = connections.some((each) => whoseIs(each) === "team");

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
                tone="secondary"
                className="min-w-0 flex-1"
              >
                {isOptional ? "None" : "Choose a connection"}
              </Text>
            )}
            <Icon icon={UnfoldMoreIcon} size={16} tone="muted" />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          align="start"
          className="max-h-96 w-(--radix-dropdown-menu-trigger-width) overflow-y-auto"
        >
          {GROUPS.map((whose) => {
            const own = connections.filter((each) => whoseIs(each) === whose);
            const label = whoseLabel(whose, place);
            if (own.length === 0)
              return whose === "team" && place.team && !hasTeams ? (
                <DropdownMenuGroup key={whose} aria-label={label}>
                  <DropdownMenuLabel>{label}</DropdownMenuLabel>
                  <TeamHasNone
                    place={place}
                    short={short?.whose === "team" ? short.sentence : null}
                  />
                </DropdownMenuGroup>
              ) : null;
            return (
              <DropdownMenuGroup key={whose} aria-label={label}>
                <DropdownMenuLabel>{label}</DropdownMenuLabel>
                {own.map((connection) => (
                  <DropdownMenuItem
                    key={connection.id}
                    onSelect={() => onSelect(connection.id)}
                  >
                    <span className="flex w-full items-center gap-2">
                      <OwnerMark whose={whose} place={place} />
                      <span className="flex min-w-0 flex-1 flex-col">
                        <Text as="span" variant="body" className="break-words">
                          {name(connection)}
                        </Text>
                        {isActedAs(connection) ? (
                          <Text as="span" variant="small" tone="secondary">
                            Everyone{" "}
                            {whose === "team"
                              ? `in ${teamInSentence(place.team?.name ?? "", "the team")}`
                              : `at ${place.orgName}`}{" "}
                            acts as this account
                          </Text>
                        ) : null}
                      </span>
                      {connection.id === chosen?.id ? (
                        <Icon
                          icon={Tick02Icon}
                          size={16}
                          role="img"
                          aria-label="Chosen"
                          className="shrink-0"
                        />
                      ) : null}
                    </span>
                  </DropdownMenuItem>
                ))}
              </DropdownMenuGroup>
            );
          })}
          <DropdownMenuSeparator />
          {isOptional ? (
            <DropdownMenuItem onSelect={onClear}>None</DropdownMenuItem>
          ) : null}
          <DropdownMenuItem onSelect={onAdd}>
            <span className="flex items-center gap-2">
              <Icon icon={PlusSignIcon} size={16} />
              {hasOwn
                ? "Connect another of mine"
                : `Connect my own ${serviceName}`}
            </span>
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}

function isActedAs({ type, owner_type }: PickedConnection) {
  return type === "oauth2" && Boolean(owner_type);
}

interface TeamHasNoneProps {
  place: RunPlace;
  /** What its own one lacks, where it has one. */
  short: string | null;
}

function TeamHasNone({ place, short }: TeamHasNoneProps) {
  const people = useWhoConnects(place);
  const who = !people
    ? null
    : people.length > 0 && people.length < 3
      ? people.map(firstName).join(" or ")
      : "A team admin";
  return (
    <div className="flex items-center gap-2 px-2 py-1.5 opacity-60">
      <OwnerMark whose="team" place={place} />
      <Text variant="small" tone="secondary">
        {short ??
          `${teamInSentence(place.team?.name ?? "", "The team")} has none.${who ? ` ${who} can connect it.` : ""}`}
      </Text>
    </div>
  );
}
