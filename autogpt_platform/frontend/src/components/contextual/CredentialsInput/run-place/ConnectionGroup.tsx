"use client";

import { Tick02Icon } from "@hugeicons/core-free-icons";

import { teamInSentence } from "@/app/(platform)/teams/helpers";
import { firstName } from "@/app/(platform)/teams/people";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import type { CredentialsMetaResponse } from "@/lib/autogpt-server-api/types";

import { getCredentialDisplayName } from "../helpers";
import { OwnerMark } from "./OwnerMark";
import {
  NEEDS_YOUR_OWN,
  couldNotLoad,
  whoseLabel,
  type RunPlace,
  type Whose,
} from "./helpers";
import { useWhoConnects } from "./useWhoConnects";

export interface PickedConnection
  extends Pick<
    CredentialsMetaResponse,
    "id" | "title" | "username" | "is_system" | "owner_type" | "mcp_auth_scheme"
  > {
  type: string;
}

interface Props {
  whose: Whose;
  place: RunPlace;
  provider: string;
  serviceName: string;
  connections: PickedConnection[];
  chosenID: string | undefined;
  /** What the one that is there lacks. */
  short: string | null;
  onSelect: (id: string) => void;
}

/** The connections of one owner, to choose from. The team's group stays when
 *  it has none, and so does one whose connection lacks something. */
export function ConnectionGroup({
  whose,
  place,
  provider,
  serviceName,
  connections,
  chosenID,
  short,
  onSelect,
}: Props) {
  const isSaid = (whose === "team" && place.team) || short;
  if (connections.length === 0 && !isSaid) return null;
  const label = whoseLabel(whose, place);
  const everyone =
    whose === "team"
      ? `in ${teamInSentence(place.team?.name ?? "", "the team")}`
      : `at ${place.orgName}`;

  return (
    <DropdownMenuGroup aria-label={label}>
      <DropdownMenuLabel>{label}</DropdownMenuLabel>
      {connections.length === 0 ? (
        <NothingToChoose
          whose={whose}
          place={place}
          why={place.ownOnly === provider ? NEEDS_YOUR_OWN : short}
        />
      ) : null}
      {connections.map((connection) => (
        <DropdownMenuItem
          key={connection.id}
          onSelect={() => onSelect(connection.id)}
        >
          <span className="flex w-full items-center gap-2">
            <OwnerMark whose={whose} place={place} />
            <span className="flex min-w-0 flex-1 flex-col">
              <Text as="span" variant="body" className="break-words">
                {getCredentialDisplayName(connection, serviceName)}
              </Text>
              {actsAsAnAccount(connection) ? (
                <Text as="span" variant="small" tone="secondary">
                  Everyone {everyone} acts as this account
                </Text>
              ) : null}
            </span>
            {connection.id === chosenID ? (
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
}

// A key pasted for an MCP server is kept as a sign-in too.
function actsAsAnAccount(connection: PickedConnection) {
  const { type, owner_type, mcp_auth_scheme } = connection;
  return type === "oauth2" && owner_type && !mcp_auth_scheme;
}

interface NothingToChooseProps {
  whose: Whose;
  place: RunPlace;
  // In place of "has none".
  why: string | null;
}

function NothingToChoose({ whose, place, why }: NothingToChooseProps) {
  const people = useWhoConnects(place);
  const team = teamInSentence(place.team?.name ?? "", "The team");
  const who = !people
    ? null
    : people.length > 0 && people.length < 3
      ? people.map(firstName).join(" or ")
      : "A team admin";
  const none = `${team} has none.${who ? ` ${who} can connect it.` : ""}`;
  return (
    <div className="flex items-center gap-2 px-2 py-1.5 opacity-60">
      <OwnerMark whose={whose} place={place} />
      <Text variant="small" tone="secondary">
        {why ?? (place.isUnread ? couldNotLoad(place) : none)}
      </Text>
    </div>
  );
}
