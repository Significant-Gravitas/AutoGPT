"use client";

import {
  ArrowRight02Icon,
  Mail01Icon,
  SquareLock02Icon,
  UserMultiple02Icon,
} from "@hugeicons/core-free-icons";

import {
  FateList,
  type Fate,
} from "@/app/(platform)/teams/components/FateList/FateList";
import { isLongTeamName, teamInSentence } from "@/app/(platform)/teams/helpers";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { ChosenOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ChosenOwner";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import { addressLike } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/helpers";
import { OwnerChoices } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/OwnerChoices";
import {
  serviceIcon,
  serviceName,
} from "@/components/contextual/IntegrationsPanel/helpers";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";

import { BlockedTeam } from "./BlockedTeam";
import { accountName, actsAs, isSignIn, whatTheyCanDo } from "./helpers";
import { withoutWhat } from "../google-parts";
import { useGiveConnectionDialog } from "./useGiveConnectionDialog";

interface Props {
  orgID: string;
  connection: CredentialsMetaResponse;
  /** Who gets it; null asks. */
  preset: ConnectOwner | null;
  /** The expert it is given for, where that is known. */
  expertName?: string;
  isOpen: boolean;
  onClose: () => void;
  onGiven: (connection: CredentialsMetaResponse, owner: ConnectOwner) => void;
  /** Opens the sign-in, for an account made for the team. */
  onSignInInstead: (owner: ConnectOwner) => void;
}

/** Giving one of the person's own connections away, for good: who will use it
 *  and as whom, before it happens. */
export function GiveConnectionDialog(props: Props) {
  const { orgID, connection, isOpen, onClose, onSignInInstead } = props;
  const dialog = useGiveConnectionDialog(props);
  const { owner, name, isGiving } = dialog;
  const account = accountName(connection);
  const service = serviceName(connection);
  const isTeam = owner?.kind === "team";
  const isLogin = connection.type === "user_password";
  const inButton = owner
    ? isTeam
      ? teamInSentence(owner.name)
      : owner.name
    : "a team";
  const address =
    isTeam && !isLongTeamName(owner.name)
      ? addressLike(owner.name, dialog.email)
      : null;

  return (
    <Dialog
      title={
        <span className="block [overflow-wrap:anywhere] lg:pr-10">
          Give {account} to {owner?.name ?? "a team"}?
        </span>
      }
      styling={{ maxWidth: "35rem" }}
      forceOpen={isOpen && isGiving}
      controlled={{
        isOpen,
        set: (open) => {
          if (!open && !isGiving) onClose();
        },
      }}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-3">
          <div className="flex items-center gap-3 rounded-xl bg-surface-muted p-3">
            <span
              aria-hidden
              className="flex size-9 shrink-0 items-center justify-center rounded-lg border border-separator bg-surface"
            >
              <IntegrationLogo provider={serviceIcon(connection)} size={20} />
            </span>
            <span className="flex min-w-0 flex-1 flex-col">
              <Text
                as="span"
                variant="body"
                weight="medium"
                className="[overflow-wrap:anywhere]"
              >
                {account}
              </Text>
              <Text as="span" variant="small" tone="secondary">
                {service} ·{" "}
                {!isSignIn(connection)
                  ? isLogin
                    ? "a username and password"
                    : "a key"
                  : actsAs(connection, dialog.email) === "you"
                    ? "signs in as you"
                    : "a sign-in"}
                {withoutWhat(connection)}
              </Text>
            </span>
          </div>

          {!owner && !dialog.isLoading && dialog.hasNobody ? (
            <Text variant="body" tone="secondary">
              You&apos;re only in General, so there is no team to give it to.
            </Text>
          ) : dialog.isAsking || !owner ? (
            <div className="flex flex-col gap-2">
              <Text id="give-to" variant="body" weight="medium">
                Which team?
              </Text>
              <div
                role="radiogroup"
                aria-labelledby="give-to"
                className="flex flex-col gap-1 rounded-xl border border-border-base p-1"
              >
                <OwnerChoices
                  teams={dialog.teams}
                  org={dialog.org}
                  orgName={dialog.orgName}
                  chosenID={owner?.id ?? null}
                  onChoose={dialog.choose}
                  describeTeam={(size) => size}
                  orgDetail={`All ${dialog.org?.memberCount} members`}
                />
                {dialog.others.map((team) => (
                  <BlockedTeam key={team.id} orgID={orgID} team={team} />
                ))}
              </div>
            </div>
          ) : (
            <>
              {props.preset ? null : (
                <ChosenOwner
                  owner={owner}
                  orgAvatarUrl={dialog.org?.avatarUrl}
                  isDisabled={isGiving}
                  onChange={dialog.askAgain}
                />
              )}
              <FateList fates={fatesFor(owner)} />
              {isSignIn(connection) ? (
                <Text variant="small" tone="muted">
                  Rather not hand over your own?{" "}
                  <Button
                    variant="link"
                    size="inline"
                    onClick={() => onSignInInstead(owner)}
                  >
                    Sign in with an account made for{" "}
                    {isTeam ? "the team" : owner.name}
                  </Button>
                  {address ? `, like ${address}` : null}.
                </Text>
              ) : null}
            </>
          )}

          <div className="sticky bottom-0 flex flex-col gap-3 bg-surface pt-3 lg:static">
            {dialog.failure || dialog.stopped ? (
              <div role="alert">
                <Text
                  variant="body"
                  tone={dialog.failure ? "error-strong" : "secondary"}
                >
                  {dialog.failure ?? dialog.stopped}
                </Text>
              </div>
            ) : null}
            <div className="flex flex-col gap-2 lg:flex-row-reverse">
              <Button
                disabled={!owner || dialog.isAsking || dialog.stopped !== null}
                loading={isGiving}
                onClick={dialog.handleGive}
              >
                Give it to {inButton}
              </Button>
              <Button variant="secondary" disabled={isGiving} onClick={onClose}>
                Keep it mine
              </Button>
            </div>
          </div>
        </div>
      </Dialog.Content>
    </Dialog>
  );

  function fatesFor({ kind }: ConnectOwner): Fate[] {
    const runs =
      kind === "team"
        ? `In ${name}'s workflows and in their own runs. So will anyone who joins ${name}.`
        : `In any team's workflows and in their own runs. So will anyone who joins ${name}.`;
    const moves: Fate = {
      icon: ArrowRight02Icon,
      text: `It moves to ${name} and leaves your list`,
      detail: `Workflows that already use it keep working. Yours too, while you're in ${name}.`,
      mark: null,
    };
    if (!isSignIn(connection))
      return [
        {
          icon: UserMultiple02Icon,
          text: `All ${owner?.memberCount} members of ${name} can use it, and the experts you choose`,
          detail: `Nobody can read the ${isLogin ? "password" : "key"}.`,
          mark: null,
        },
        moves,
        {
          icon: SquareLock02Icon,
          text: "You can't take it back",
          detail: `${name.replace(/^the/, "The")} can only remove it.`,
          mark: null,
          isWarning: true,
        },
      ];
    const as = actsAs(connection, dialog.email);
    const abilities = whatTheyCanDo(connection, as === "you");
    return [
      {
        icon: UserMultiple02Icon,
        text: `${dialog.who} will act as ${as} at ${service}`,
        detail: runs,
        mark: null,
      },
      ...(abilities ? [{ icon: Mail01Icon, text: abilities, mark: null }] : []),
      moves,
      {
        icon: SquareLock02Icon,
        text: "You can't take it back",
        detail: `${name.replace(/^the/, "The")} can only remove it, which signs it out at ${service} for everyone.`,
        mark: null,
        isWarning: true,
      },
    ];
  }
}
