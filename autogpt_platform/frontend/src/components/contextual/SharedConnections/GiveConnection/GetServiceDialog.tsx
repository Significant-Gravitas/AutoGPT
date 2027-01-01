"use client";

import { isLongTeamName, teamInSentence } from "@/app/(platform)/teams/helpers";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import { addressLike } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/helpers";
import { serviceLabelFromIcon } from "@/components/contextual/IntegrationsPanel/helpers";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { PlusSignIcon } from "@hugeicons/core-free-icons";

import { ConnectionRow } from "../ConnectionRow";
import { kindOf } from "../connection-kind";
import { accountName, ownLine } from "./helpers";

interface Props {
  provider: string;
  team: ConnectOwner;
  own: CredentialsMetaResponse[];
  /** Why nothing new can be connected. Giving still works then. */
  stopped: string | null;
  isOpen: boolean;
  onClose: () => void;
  onGive: (connection: CredentialsMetaResponse) => void;
  onConnect: () => void;
}

/** A service the team has none of, where the person has a connection of their
 *  own: that one, or a new one. */
export function GetServiceDialog({
  provider,
  team,
  own,
  stopped,
  isOpen,
  onClose,
  onGive,
  onConnect,
}: Props) {
  const { user } = useAuth();
  const service = serviceLabelFromIcon(provider);
  const name = teamInSentence(team.name, "the team");
  const asSignIn = own.some((each) => kindOf(each) === "sign-in");
  const address = isLongTeamName(team.name)
    ? null
    : addressLike(team.name, user?.email);

  return (
    <Dialog
      title={`Get ${service} for ${teamInSentence(team.name)}`}
      styling={{ maxWidth: "35rem" }}
      controlled={{
        isOpen,
        set: (open) => {
          if (!open) onClose();
        },
      }}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-5">
          <Text variant="body" tone="secondary">
            {team.memberCount === 1
              ? `Anyone who joins ${name} will be able to use it, and the experts you choose. You're the only one in it now.`
              : `All ${team.memberCount} members of ${name} will be able to use it, and the experts you choose.`}
          </Text>
          <section
            aria-label="Give one of yours"
            className="flex flex-col gap-2"
          >
            <div className="flex flex-wrap items-baseline gap-x-2">
              <Text as="h3" variant="small" weight="medium">
                Give one of yours
              </Text>
              <Text as="span" variant="small" tone="muted">
                It becomes {name}&apos;s for good
              </Text>
            </div>
            <ul className="divide-y divide-separator rounded-2xl bg-surface smooth-shadow-ring-sm">
              {own.map((connection) => (
                <ConnectionRow
                  key={connection.id}
                  connection={connection}
                  title={accountName(connection)}
                  detail={ownLine(connection, user?.email)}
                >
                  <Button
                    variant="secondary"
                    size="small"
                    aria-label={`Give ${accountName(connection)}`}
                    onClick={() => onGive(connection)}
                  >
                    Give
                  </Button>
                </ConnectionRow>
              ))}
            </ul>
          </section>
          <section className="flex flex-col items-start gap-2">
            <Text as="h3" variant="small" weight="medium">
              {asSignIn
                ? `Or sign in to another ${service} account`
                : "Or add a key"}
            </Text>
            {asSignIn ? (
              <Text variant="small" tone="secondary">
                Use one made for the team if you have it
                {address ? `, like ${address}` : null}. Everyone in {name} acts
                as the account you sign in with. It is {name}&apos;s from then
                on, and you can&apos;t take it back.
              </Text>
            ) : null}
            <Button
              variant="secondary"
              size="small"
              leadingIcon={PlusSignIcon}
              disabled={stopped !== null}
              onClick={onConnect}
            >
              {asSignIn ? "Sign in" : "Connect"} for {teamInSentence(team.name)}
            </Button>
            {stopped ? (
              <Text variant="small" tone="muted">
                {stopped}
              </Text>
            ) : null}
          </section>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
