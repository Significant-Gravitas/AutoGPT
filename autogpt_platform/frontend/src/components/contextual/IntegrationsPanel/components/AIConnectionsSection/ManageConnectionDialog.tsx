"use client";

import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { useState } from "react";
import { useGetV1CodexAccount } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { AIConnectionOffer } from "@/app/api/__generated__/models/aIConnectionOffer";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { useOAuthConnect } from "../ConnectServiceDialog/components/DetailView/useOAuthConnect";
import { DeleteConfirmDialog } from "../DeleteConfirmDialog/DeleteConfirmDialog";
import { useDeleteIntegration } from "../hooks/useDeleteIntegration";
import { microsoftAccessLabels } from "./helpers";

interface Props {
  connection: AIConnectionOffer | null;
  credential?: CredentialsMetaResponse;
  credentialsFailed?: boolean;
  onRetryCredentials?: () => void;
  /** Why it can't be connected again, if so. */
  offReason: string | null;
  onOpenChange: (open: boolean) => void;
}

/**
 * Single-account first pass. Deliberately shows no usage figure and no reset
 * window: the only numbers available would be from whenever they were last
 * observed, and a stale window presented as current is worse than none —
 * especially on the reconnect path, where authorization is already invalid.
 */
export function ManageConnectionDialog({
  connection,
  credential,
  credentialsFailed,
  onRetryCredentials,
  offReason,
  onOpenChange,
}: Props) {
  if (connection?.auth_provider === "microsoft_365_copilot") {
    return (
      <Microsoft365CopilotConnectionDialog
        connection={connection}
        credential={credential}
        credentialsFailed={credentialsFailed}
        onRetryCredentials={onRetryCredentials}
        onOpenChange={onOpenChange}
      />
    );
  }

  if (connection?.auth_provider === "xai") {
    return (
      <GrokConnectionDialog
        connection={connection}
        credential={credential}
        onOpenChange={onOpenChange}
      />
    );
  }

  return (
    <ChatGPTConnectionDialog
      connection={connection}
      credential={credential}
      offReason={offReason}
      onOpenChange={onOpenChange}
    />
  );
}

interface GrokProps {
  connection: AIConnectionOffer;
  credential?: CredentialsMetaResponse;
  onOpenChange: (open: boolean) => void;
}

/** A pasted key has nothing to reconnect: replacing it is disconnect, then add. */
function GrokConnectionDialog({
  connection,
  credential,
  onOpenChange,
}: GrokProps) {
  const [forceMessage, setForceMessage] = useState<string | null>(null);
  const { remove, isPending: isDisconnecting } = useDeleteIntegration();
  const credentialId = connection.credential_id;
  // With several keys the server's name for the row carries the key's title.
  const keyName = credential?.title ?? connection.display_name;

  async function disconnect(force = false) {
    if (!credentialId) return;
    const target = { id: credentialId, provider: "xai", name: keyName };
    const result = await remove([target], force);
    const confirmation = result.needsConfirmation[0];
    if (confirmation) {
      setForceMessage(confirmation.message);
      return;
    }
    if (result.succeeded.length === 0) return;

    setForceMessage(null);
    onOpenChange(false);
  }

  return (
    <>
      <Dialog
        title="Grok"
        styling={{ maxWidth: "28rem" }}
        controlled={{
          isOpen: forceMessage === null,
          set: (open) => {
            if (!open && forceMessage !== null) return;
            onOpenChange(open);
          },
        }}
      >
        <Dialog.Content>
          <div className="flex flex-col gap-4">
            <div className="flex flex-col gap-1">
              <Text variant="small" tone="muted">
                Connected API key
              </Text>
              <Text variant="body" weight="medium">
                {keyName}
              </Text>
            </div>

            <Text variant="small" tone="body">
              {connection.is_default
                ? "New chats start on this key, and xAI bills your account."
                : "Chats you route here are billed by xAI instead of using AutoGPT credits."}
            </Text>

            <div className="flex justify-end pt-2">
              <Button
                variant="destructive"
                size="small"
                onClick={() => void disconnect()}
                loading={isDisconnecting}
              >
                Disconnect
              </Button>
            </div>

            <Text variant="small" tone="muted">
              Disconnecting stops chats and workflows using this key. Your chat
              history is kept. To replace the key, disconnect it and add the new
              one.
            </Text>
          </div>
        </Dialog.Content>
      </Dialog>

      <DeleteConfirmDialog
        open={forceMessage !== null}
        onOpenChange={(open) => {
          if (!open) setForceMessage(null);
        }}
        itemNames={[keyName]}
        isPending={isDisconnecting}
        onConfirm={() => void disconnect(true)}
        variant="force"
        notice={forceMessage ?? undefined}
      />
    </>
  );
}

function ChatGPTConnectionDialog({
  connection,
  credential,
  offReason,
  onOpenChange,
}: Props) {
  const credentialId = connection?.credential_id ?? null;
  const [forceMessage, setForceMessage] = useState<string | null>(null);
  const account = credential?.username ?? undefined;

  // Asked for only while this dialog is open. Reading it leases a runtime
  // against the provider, so it must never run on the list behind — and it
  // means what is shown was true a moment ago rather than whenever the
  // connection was last used.
  const accountQuery = useGetV1CodexAccount(credentialId ?? "", {
    query: {
      enabled: credentialId !== null,
      staleTime: 0,
      retry: false,
      // A window-focus refetch would lease another provider runtime while
      // the same snapshot is already visible. Reopening Manage is the user's
      // explicit refresh boundary.
      refetchOnWindowFocus: false,
    },
  });
  const accountResponse =
    accountQuery.data?.status === 200 ? accountQuery.data.data : undefined;
  const snapshot = accountResponse?.connected ? accountResponse : undefined;
  const requiresReconnect =
    accountResponse !== undefined && !accountResponse.connected;

  function setManageOpen(open: boolean) {
    if (!open) setForceMessage(null);
    onOpenChange(open);
  }

  const { connect, isPending: isReconnecting } = useOAuthConnect({
    provider: "codex",
    onSuccess: () => setManageOpen(false),
  });

  const { remove, isPending: isDisconnecting } = useDeleteIntegration();

  async function disconnect(force = false) {
    if (!credentialId) return;
    const target = {
      id: credentialId,
      provider: "codex",
      name: account ?? "ChatGPT",
    };
    const result = await remove([target], force);
    const confirmation = result.needsConfirmation[0];
    if (confirmation) {
      setForceMessage(confirmation.message);
      return;
    }
    if (result.succeeded.length === 0) return;

    setForceMessage(null);
    setManageOpen(false);
  }

  return (
    <>
      <Dialog
        title="ChatGPT"
        styling={{ maxWidth: "28rem" }}
        controlled={{
          isOpen: connection !== null && forceMessage === null,
          set: (open) => {
            // Opening the force-confirmation dialog intentionally hides this
            // one. Radix reports that controlled close through this callback;
            // keep the connection selected so Cancel can return here.
            if (!open && forceMessage !== null) return;
            setManageOpen(open);
          },
        }}
      >
        <Dialog.Content>
          <div className="flex flex-col gap-4">
            <div className="flex flex-col gap-1">
              <Text variant="small" tone="muted">
                Connected account
              </Text>
              <Text variant="body" weight="medium">
                {snapshot?.email ?? account ?? "Your ChatGPT account"}
              </Text>
              {accountQuery.isLoading ? (
                <Text variant="small" tone="muted">
                  Checking with ChatGPT…
                </Text>
              ) : accountQuery.isError ? (
                <Text variant="small" tone="muted">
                  Could not reach ChatGPT to confirm the plan on this account.
                </Text>
              ) : requiresReconnect ? (
                <Text variant="small" tone="warning">
                  ChatGPT says this connection needs to be reconnected.
                </Text>
              ) : (
                snapshot?.plan_type && (
                  <span className="mt-1 flex flex-wrap gap-2">
                    <span className="rounded-lg bg-accent-surface px-2 py-0.5 text-body-sm leading-5 font-medium text-accent-strong">
                      {snapshot.plan_type} plan
                    </span>
                  </span>
                )
              )}
            </div>

            <Text variant="small" tone="muted">
              ChatGPT identifies the workspace behind this connection only by an
              internal id, so it cannot be named here yet.
            </Text>

            <Text variant="small" tone="body">
              {connection?.is_default
                ? "New chats start on this connection and run on your ChatGPT plan."
                : "Chats you route here run on your ChatGPT plan instead of AutoGPT credits."}
            </Text>

            <div className="flex flex-col gap-2 pt-2 sm:flex-row sm:justify-end">
              <ReadOnlyReasonTooltip reason={offReason}>
                <Button
                  variant="secondary"
                  size="small"
                  onClick={connect}
                  loading={isReconnecting}
                  disabled={isDisconnecting || offReason !== null}
                >
                  Reconnect
                </Button>
              </ReadOnlyReasonTooltip>
              <Button
                variant="destructive"
                size="small"
                onClick={() => void disconnect()}
                loading={isDisconnecting}
                disabled={isReconnecting}
              >
                Disconnect
              </Button>
            </div>

            <Text variant="small" tone="muted">
              Disconnecting stops new chats running on your ChatGPT plan. Your
              chat history is kept, and your other integrations are unaffected.
            </Text>
          </div>
        </Dialog.Content>
      </Dialog>

      <DeleteConfirmDialog
        open={forceMessage !== null}
        onOpenChange={(open) => {
          if (!open) setForceMessage(null);
        }}
        itemNames={[account ?? "ChatGPT"]}
        isPending={isDisconnecting}
        onConfirm={() => void disconnect(true)}
        variant="force"
        notice={forceMessage ?? undefined}
      />
    </>
  );
}

interface MicrosoftProps {
  connection: AIConnectionOffer;
  credential?: CredentialsMetaResponse;
  credentialsFailed?: boolean;
  onRetryCredentials?: () => void;
  onOpenChange: (open: boolean) => void;
}

function Microsoft365CopilotConnectionDialog({
  connection,
  credential,
  credentialsFailed,
  onRetryCredentials,
  onOpenChange,
}: MicrosoftProps) {
  const [forceMessage, setForceMessage] = useState<string | null>(null);
  const { remove, isPending: isDisconnecting } = useDeleteIntegration();
  const credentialId = connection.credential_id;
  const accessLabels = microsoftAccessLabels(credential?.scopes);
  const displayName =
    credential?.title && credential.title !== "Microsoft 365 Copilot"
      ? credential.title
      : undefined;

  const accountName = credential?.username ?? "Microsoft 365 Copilot";
  // Copilot now runs on the account's one Microsoft connection; removing it
  // removes mail, calendar and files too. Older Copilot-only connections
  // still disconnect on their own.
  const isFullConnection = credential?.provider === "microsoft";

  function setManageOpen(open: boolean) {
    if (!open) setForceMessage(null);
    onOpenChange(open);
  }

  async function disconnect(force = false) {
    // Copilot may run on the account's whole Microsoft connection, and only
    // the account says which connection a disconnect removes.
    if (!credentialId || !credential) return;
    const target = {
      id: credentialId,
      provider: credential.provider,
      name: accountName,
    };
    const result = await remove([target], force);
    const confirmation = result.needsConfirmation[0];
    if (confirmation) {
      setForceMessage(confirmation.message);
      return;
    }
    if (result.succeeded.length === 0) return;

    setForceMessage(null);
    setManageOpen(false);
  }

  return (
    <>
      <Dialog
        title="Microsoft 365 Copilot"
        styling={{ maxWidth: "32rem" }}
        controlled={{
          isOpen: forceMessage === null,
          set: (open) => {
            if (!open && forceMessage !== null) return;
            setManageOpen(open);
          },
        }}
      >
        <Dialog.Content>
          <div className="flex flex-col gap-5">
            <div className="flex flex-col gap-1">
              <Text variant="small" tone="muted">
                Connected work account
              </Text>
              <Text variant="body" weight="medium">
                {displayName ??
                  credential?.username ??
                  "Microsoft 365 Copilot account"}
              </Text>
              {displayName && credential?.username && (
                <Text variant="small" tone="body">
                  {credential.username}
                </Text>
              )}
              {!credential?.username && (
                <Text variant="small" tone="muted">
                  Reconnect once to show the signed-in account here.
                </Text>
              )}
            </div>

            <div className="flex flex-col gap-2">
              <Text variant="small" weight="medium" tone="body">
                Access granted
              </Text>
              {accessLabels.length > 0 ? (
                <div className="flex flex-wrap gap-2">
                  {accessLabels.map((label) => (
                    <span
                      key={label}
                      className="rounded-lg bg-surface-hover px-2 py-0.5 text-body-sm leading-5 font-medium text-foreground-body"
                    >
                      {label}
                    </span>
                  ))}
                </div>
              ) : (
                <Text variant="small" tone="muted">
                  Reconnect once to refresh the access shown here.
                </Text>
              )}
            </div>

            <Text variant="small" tone="body">
              Microsoft still limits every answer to content this work account
              can already access in Microsoft 365.
            </Text>

            {!credential && credentialsFailed && (
              <div className="flex items-center justify-between gap-2">
                <Text variant="small" tone="body">
                  Couldn&apos;t load this account.
                </Text>
                <Button
                  variant="ghost"
                  size="small"
                  onClick={onRetryCredentials}
                >
                  Try again
                </Button>
              </div>
            )}

            <div className="flex justify-end pt-1">
              <Button
                variant="destructive"
                size="small"
                disabled={!credential}
                onClick={() => void disconnect()}
                loading={isDisconnecting}
              >
                Disconnect
              </Button>
            </div>

            <Text variant="small" tone="muted">
              {isFullConnection
                ? "Disconnecting removes this Microsoft account from AutoGPT, including its mail, calendar and files. Your chat history is kept."
                : "Disconnecting stops new chats using this Copilot subscription. Your chat history is kept, and your other integrations are unaffected."}
            </Text>
          </div>
        </Dialog.Content>
      </Dialog>

      <DeleteConfirmDialog
        open={forceMessage !== null}
        onOpenChange={(open) => {
          if (!open) setForceMessage(null);
        }}
        itemNames={[accountName]}
        isPending={isDisconnecting}
        onConfirm={() => void disconnect(true)}
        variant="force"
        notice={forceMessage ?? undefined}
      />
    </>
  );
}
