"use client";

import {
  AiUserIcon,
  Key01Icon,
  Logout03Icon,
  PlugSocketIcon,
  UserMultiple02Icon,
} from "@hugeicons/core-free-icons";

import {
  FateList,
  type Fate,
} from "@/app/(platform)/teams/components/FateList/FateList";
import { teamInSentence } from "@/app/(platform)/teams/helpers";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { ConnectionRow } from "./ConnectionRow";
import { isSignedOutWhenRemoved, kindOf } from "./connection-kind";
import { accountLine } from "./helpers";
import { useRemoveConnectionDialog } from "./useRemoveConnectionDialog";

export interface ConnectionOwner {
  kind: "team" | "organization";
  name: string;
  // Null while it isn't known.
  memberCount: number | null;
}

interface Props {
  orgID: string;
  connection: SharedCredentialMeta;
  owner: ConnectionOwner;
  /** The experts that use it; null while that isn't known. */
  users: string[] | null;
  /** The experts of whom it can't be told. */
  unknownUsers: string[];
  /** What stays connected, as one phrase. */
  kept: string | null;
  isOpen: boolean;
  onClose: () => void;
}

/** Removing a connection for everyone who uses it: what stops, what stays,
 *  and why it can't be when a trigger still needs it. */
export function RemoveConnectionDialog({
  orgID,
  connection,
  owner,
  users,
  unknownUsers,
  kept,
  isOpen,
  onClose,
}: Props) {
  const service = serviceName(connection);
  const { isRemoving, isInUse, hasFailed, handleRemove } =
    useRemoveConnectionDialog({
      orgID,
      connection,
      service,
      ownerName: owner.name,
      onClose,
    });
  const isTeam = owner.kind === "team";
  const name = isTeam ? teamInSentence(owner.name) : owner.name;

  return (
    <Dialog
      title={
        <span className="block lg:pr-10">
          {isInUse
            ? `${service} can't be removed yet`
            : `Remove ${service} from ${owner.name}?`}
        </span>
      }
      styling={{ maxWidth: "35rem" }}
      forceOpen={isOpen && isRemoving}
      controlled={{
        isOpen,
        set: (open) => {
          if (!open && !isRemoving) onClose();
        },
      }}
    >
      <Dialog.Content>
        {isInUse ? (
          <div className="flex flex-col gap-3">
            <ul className="rounded-xl bg-surface-muted">
              <ConnectionRow
                connection={connection}
                detail={accountLine(connection)}
              />
            </ul>
            <Text variant="body" tone="secondary">
              A trigger uses this connection. Remove the trigger first.
            </Text>
            <div className="flex flex-col pt-3 lg:flex-row lg:justify-end">
              <Button variant="secondary" onClick={onClose}>
                Close
              </Button>
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-3">
            <Text variant="body" tone="secondary">
              {isTeam
                ? `It stops for everyone in ${name}${owner.memberCount === 1 ? "" : ", not only for you"}.`
                : `It stops for everyone at ${name}.`}
            </Text>
            <FateList
              fates={fatesOf({
                connection,
                service,
                owner,
                name,
                users,
                unknownUsers,
                kept,
              })}
            />
            <Text variant="small" tone="muted">
              It can&apos;t be put back. To use {service} again, someone
              connects it again.
            </Text>
            {hasFailed ? (
              <div role="alert">
                <Text variant="body" tone="error-strong">
                  Couldn&apos;t remove {service}. Please try again.
                </Text>
              </div>
            ) : null}
            <div className="flex flex-col gap-2 pt-3 lg:flex-row-reverse">
              <Button
                variant="destructive"
                loading={isRemoving}
                onClick={handleRemove}
              >
                Remove for everyone {isTeam ? "in" : "at"} {name}
              </Button>
              <Button
                variant="secondary"
                disabled={isRemoving}
                onClick={onClose}
              >
                Keep it
              </Button>
            </div>
          </div>
        )}
      </Dialog.Content>
    </Dialog>
  );
}

const ANY_OF = new Intl.ListFormat("en-GB", { type: "disjunction" });

interface FatesArgs
  extends Pick<
    Props,
    "connection" | "owner" | "users" | "unknownUsers" | "kept"
  > {
  service: string;
  // As a sentence says it.
  name: string;
}

function fatesOf({
  connection,
  service,
  owner,
  name,
  users,
  unknownUsers,
  kept,
}: FatesArgs) {
  const isTeam = owner.kind === "team";
  const fates: Fate[] = [
    {
      icon: UserMultiple02Icon,
      text: whoStops(owner, name),
      detail: isTeam
        ? `In ${name}'s workflows and in ${owner.memberCount === 1 ? "your" : "their"} own runs`
        : undefined,
      mark: "Stops",
    },
  ];
  if (!isTeam)
    fates.push({
      icon: AiUserIcon,
      text: "Every team's experts that use it stop using it",
      mark: "Stops",
    });
  else if (users && users.length > 0)
    fates.push({
      icon: AiUserIcon,
      text:
        users.length === 1
          ? `${users[0]} stops using it`
          : users.length === 2
            ? `${users[0]} and ${users[1]} stop using it`
            : `${users.length} experts stop using it`,
      detail: `Until ${users.length === 1 ? `${users[0]} is` : "they are"} given another ${service} connection`,
      mark: "Stops",
    });
  if (isTeam && !users)
    fates.push({
      icon: AiUserIcon,
      text: "It isn't known which experts use it",
      mark: null,
    });
  else if (isTeam && unknownUsers.length > 0)
    fates.push({
      icon: AiUserIcon,
      text: `It isn't known whether ${ANY_OF.format(unknownUsers)} ${unknownUsers.length === 1 ? "uses" : "use"} it`,
      mark: null,
    });
  fates.push(whatBecomesOfIt(connection, service));
  if (kept) fates.push({ icon: PlugSocketIcon, text: kept, mark: "Kept" });
  return fates;
}

function whatBecomesOfIt(
  connection: SharedCredentialMeta,
  service: string,
): Fate {
  switch (kindOf(connection)) {
    case "sign-in":
      if (!isSignedOutWhenRemoved(connection))
        return {
          icon: Key01Icon,
          text: "It is deleted here",
          detail: `It may keep working at ${service} until someone turns it off there.`,
          mark: null,
        };
      return {
        icon: Logout03Icon,
        text: `${connection.username || connection.title || "The account"} is signed out at ${service}`,
        mark: null,
      };
    case "login":
      return {
        icon: Key01Icon,
        text: "The username and password are deleted here",
        detail: `The password stays the same at ${service} until someone changes it there.`,
        mark: null,
      };
    default:
      return {
        icon: Key01Icon,
        text: "The key is deleted here",
        detail: `It keeps working at ${service} until someone turns it off there.`,
        mark: null,
      };
  }
}

function whoStops({ kind, memberCount }: ConnectionOwner, name: string) {
  if (memberCount === 1) return "You stop using it";
  return memberCount === null
    ? `Everyone ${kind === "team" ? "in" : "at"} ${name} stops using it`
    : `All ${memberCount} members of ${name} stop using it`;
}
