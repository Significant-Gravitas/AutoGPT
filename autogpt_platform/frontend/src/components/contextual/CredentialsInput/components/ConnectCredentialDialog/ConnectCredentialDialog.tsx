"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Button } from "@/components/atoms/Button/Button";
import { ConnectMethodView } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/ConnectMethodView/ConnectMethodView";
import {
  AuthType,
  type AuthMethod,
  type ConnectableProvider,
} from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/helpers";
import { getConnectableCredentialTypes } from "@/hooks/useCredentials";
import { getDiscriminatorValue } from "@/components/renderers/InputRenderer/custom/CredentialField/helpers";
import { MICROSOFT_PROVIDER } from "@/lib/microsoft-setup";
import { getHostFromUrl } from "@/lib/utils/url";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import type { BlockIOCredentialsSubSchema } from "@/lib/autogpt-server-api/types";
import { useState } from "react";
import { ExistingCredentialsView } from "./components/ExistingCredentialsView/ExistingCredentialsView";
import { MicrosoftConnectView } from "./components/MicrosoftConnectView/MicrosoftConnectView";
import type { ExistingCredentialsOffer } from "./helpers";
import { useConnectCredentialDialog } from "./useConnectCredentialDialog";
import { credentialService } from "../../service-identity";

const KNOWN_AUTH_METHODS: ReadonlySet<AuthMethod> = new Set(
  Object.values(AuthType),
);

interface Props {
  schema: BlockIOCredentialsSubSchema;
  provider: string;
  displayName: string;
  /** The requesting node's other inputs, which carry the URL a host-scoped
   *  credential is for. */
  siblingInputs?: Record<string, unknown>;
  /** Existing account to upgrade in place rather than signing in afresh. */
  credentialID?: string;
  /** Accounts to offer before the connect methods. With none, or once the
   *  user picks Add new, the dialog is the plain connect flow. */
  existing?: ExistingCredentialsOffer;
  open: boolean;
  onClose: () => void;
  /** Fires only on a completed sign-in, unlike onClose, with the credential
   *  the flow produced when it reports one. Using an existing account goes
   *  through `existing.onUse` instead. */
  onConnected?: (credential?: CredentialsMetaResponse) => void;
}

/** The onboarding connect flow (logo pair, "Connect AutoGPT to X",
 *  method cards with the API-key form inlined) scoped to a single
 *  provider — used by CredentialsInput's "Add credential" action so the
 *  copilot and the onboarding funnel ask for credentials the same way. */
export function ConnectCredentialDialog({
  schema,
  provider,
  displayName,
  siblingInputs,
  credentialID,
  existing,
  open,
  onClose,
  onConnected,
}: Props) {
  const [addingNew, setAddingNew] = useState(false);
  const [chosenId, setChosenId] = useState<string | null>(null);
  // The account the user chose to sign in to again. It becomes the upgrade
  // target, so the sign-in widens that account rather than adding another.
  const [updatingId, setUpdatingId] = useState<string | null>(null);
  const {
    selectedMethod,
    setSelectedMethod,
    apiKeyForm,
    handleApiKeySubmit,
    showContinue,
    isContinueDisabled,
    isConnecting,
    handleContinue,
    connectOAuth,
    oauthServer,
    reset,
  } = useConnectCredentialDialog({
    provider,
    onConnected: handleConnected,
    scopes: schema.credentials_scopes,
    // Add new asks for a second account, not a re-auth: keeping the upgrade
    // target would sign the user back into the very account they are trying
    // to add another alongside.
    credentialID: addingNew ? undefined : (updatingId ?? credentialID),
  });

  const offered = existing?.credentials ?? [];
  const showExisting = offered.length > 0 && !addingNew && !updatingId;
  const isUpdating = existing?.purpose === "update";
  const isChoosing = existing?.purpose === "choose" || isUpdating;
  // Handing an expert one of several accounts defaults to the first; choosing
  // which of your own accounts to run on starts with none picked.
  const chosen =
    offered.find((c) => c.id === chosenId) ??
    (isChoosing ? undefined : offered[0]);

  function resetAll() {
    reset();
    setAddingNew(false);
    setChosenId(null);
    setUpdatingId(null);
  }

  function handleClose() {
    resetAll();
    onClose();
  }

  // The hook has already reset by the time it calls this.
  function handleConnected(credential?: CredentialsMetaResponse) {
    setAddingNew(false);
    setChosenId(null);
    setUpdatingId(null);
    onConnected?.(credential);
    onClose();
  }

  // The self-submitting methods complete inside ConnectMethodView, bypassing
  // the hook, so this is the only place their reset can happen.
  function handleInlineConnectSuccess(credential?: CredentialsMetaResponse) {
    reset();
    handleConnected(credential);
  }

  async function handleUseExisting() {
    if (!existing || !chosen) return;
    if (isUpdating) {
      // Nothing is usable yet: move on to the sign-in, aimed at this account.
      setUpdatingId(chosen.id);
      return;
    }
    if (await existing.onUse(chosen)) handleClose();
  }

  // The block that wants the credential names the URL it will call, either
  // as a sibling input or, for a saved graph, in the schema's discriminator.
  const discriminatorUrl = getDiscriminatorValue(siblingInputs ?? {}, schema);
  const hostScopedHost = discriminatorUrl
    ? (getHostFromUrl(discriminatorUrl) ?? undefined)
    : undefined;

  const service = credentialService({
    ...schema,
    discriminator_values: discriminatorUrl
      ? [discriminatorUrl]
      : schema.discriminator_values,
  });
  const connectable: ConnectableProvider = {
    id: provider,
    serviceId: provider,
    name: service?.name ?? displayName,
    iconId: service?.icon,
    description: null,
    supportedAuthTypes: getConnectableCredentialTypes(
      schema.credentials_types ?? [],
    ).filter((t): t is AuthMethod => KNOWN_AUTH_METHODS.has(t as AuthMethod)),
  };
  const guided =
    (connectable.supportedAuthTypes.includes(AuthType.oauth2) &&
      connectable.supportedAuthTypes.every(
        (method) => method === AuthType.oauth2 || method === AuthType.api_key,
      )) ||
    Boolean(service?.name);
  const isMicrosoft = provider === MICROSOFT_PROVIDER;

  return (
    <Dialog
      title={isMicrosoft && !showExisting ? "Connect Microsoft" : undefined}
      styling={{ maxWidth: "30rem" }}
      controlled={{
        isOpen: open,
        set: (next) => {
          if (!next) handleClose();
        },
      }}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-5 pb-2">
          {showExisting ? (
            <ExistingCredentialsView
              provider={provider}
              displayName={displayName}
              credentials={offered}
              selectedId={chosen?.id ?? null}
              onSelect={setChosenId}
              purpose={existing?.purpose}
            />
          ) : isMicrosoft ? (
            <MicrosoftConnectView
              requiredScopes={schema.credentials_scopes}
              credentialID={
                addingNew ? undefined : (updatingId ?? credentialID)
              }
              addingNew={addingNew}
              onDone={handleInlineConnectSuccess}
            />
          ) : (
            <ConnectMethodView
              workflowConnect={
                guided
                  ? {
                      onSignIn: connectOAuth,
                      isConnecting,
                      service,
                      server: oauthServer,
                    }
                  : undefined
              }
              provider={connectable}
              selectedMethod={selectedMethod}
              onSelectMethod={setSelectedMethod}
              apiKeyForm={apiKeyForm}
              onApiKeySubmit={handleApiKeySubmit}
              hostScopedHost={hostScopedHost}
              oauthServer={oauthServer}
              onInlineConnectSuccess={handleInlineConnectSuccess}
            />
          )}
          {showExisting && existing?.error && (
            <span
              role="alert"
              className="text-center text-caption text-error-foreground"
            >
              {existing.error}
            </span>
          )}
          <div className="flex items-center justify-end gap-3">
            {(showExisting || !isMicrosoft) && (
              <Button variant="secondary" size="small" onClick={handleClose}>
                Cancel
              </Button>
            )}
            {showExisting ? (
              <>
                <Button
                  variant="outline"
                  size="small"
                  disabled={existing?.isPending}
                  onClick={() => setAddingNew(true)}
                >
                  Add new
                </Button>
                <Button
                  variant="primary"
                  size="small"
                  loading={existing?.isPending}
                  disabled={!chosen}
                  onClick={handleUseExisting}
                >
                  {existing?.isPending
                    ? "Granting…"
                    : isUpdating
                      ? "Update this account"
                      : isChoosing
                        ? "Use this account"
                        : "Use existing"}
                </Button>
              </>
            ) : (
              !guided &&
              !isMicrosoft &&
              showContinue && (
                <Button
                  variant="primary"
                  size="small"
                  disabled={isContinueDisabled}
                  loading={isConnecting}
                  onClick={handleContinue}
                >
                  {isConnecting ? "Connecting…" : "Continue"}
                </Button>
              )
            )}
          </div>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
