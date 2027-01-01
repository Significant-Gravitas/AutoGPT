"use client";

import { FateList } from "@/app/(platform)/teams/components/FateList/FateList";
import { isLongTeamName, teamInSentence } from "@/app/(platform)/teams/helpers";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Link } from "@/components/atoms/Link/Link";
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
import { fatesOfGiving } from "./fates";
import { accountName, actsAs, isSignIn } from "./helpers";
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
                  isDisabled={isGiving || dialog.isLost}
                  onChange={dialog.askAgain}
                />
              )}
              <FateList
                fates={fatesOfGiving({
                  connection,
                  owner,
                  name,
                  who: dialog.who,
                  email: dialog.email,
                })}
              />
              {isSignIn(connection) &&
              dialog.canSignInInstead &&
              !dialog.failure ? (
                <Text variant="small" tone="muted">
                  Rather not hand over your own?{" "}
                  <Link
                    variant="secondary"
                    size="small"
                    tone="inherit"
                    href={
                      isTeam
                        ? `/teams/${owner.id}?tab=experts`
                        : "/settings/integrations"
                    }
                    onClick={(event) => {
                      event.preventDefault();
                      onSignInInstead(owner);
                    }}
                  >
                    Sign in with an account made for{" "}
                    {isTeam ? "the team" : owner.name}
                  </Link>
                  {address ? `, like ${address}` : null}.
                </Text>
              ) : null}
            </>
          )}

          <div className="flex flex-col gap-3 pt-3">
            {dialog.failure ? (
              <div role="alert">
                <Text variant="body" tone="error-strong">
                  {dialog.failure}
                </Text>
              </div>
            ) : null}
            <div className="flex flex-col gap-2 lg:flex-row-reverse">
              <Button
                disabled={!owner || dialog.isAsking || dialog.isLost}
                loading={isGiving}
                onClick={dialog.handleGive}
              >
                Give it to {inButton}
              </Button>
              <Button variant="secondary" disabled={isGiving} onClick={onClose}>
                {dialog.isLost ? "Close" : "Keep it mine"}
              </Button>
            </div>
          </div>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
