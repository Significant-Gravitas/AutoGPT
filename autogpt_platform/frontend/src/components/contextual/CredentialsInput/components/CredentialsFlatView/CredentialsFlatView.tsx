import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { serviceLabelFromIcon } from "@/components/contextual/IntegrationsPanel/helpers";
import { InformationTooltip } from "@/components/molecules/InformationTooltip/InformationTooltip";
import {
  BlockIOCredentialsSubSchema,
  CredentialsMetaInput,
} from "@/lib/autogpt-server-api/types";
import { Alert02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { integrationIconSrc } from "@/components/molecules/IntegrationLogo/helpers";
import { CredentialsProvidersContext } from "@/providers/agent-credentials/credentials-provider";
import { useContext, useState } from "react";
import { AyrshareConnectButton } from "../AyrshareConnectButton/AyrshareConnectButton";
import { getCredentialDisplayName } from "../../helpers";
import { RunConnection } from "../../run-place/RunConnection";
import { whoseIs, whoseLabel } from "../../run-place/helpers";
import { useRunPlace } from "../../run-place/RunPlaceProvider";
import { CredentialRow } from "../CredentialRow/CredentialRow";
import { CredentialsSelect } from "../CredentialsSelect/CredentialsSelect";

type Credential = {
  id: string;
  title?: string;
  username?: string;
  type: string;
  provider: string;
  is_managed?: boolean;
  is_system?: boolean;
  owner_type?: "TEAM" | "ORG";
  scopes?: string[];
  mcp_auth_scheme?: "basic" | "bearer" | null;
};

function ProviderConnectRow({
  provider,
  displayName,
  actionButtonText,
  connectOffReason,
  onAddCredential,
}: {
  provider: string;
  displayName: string;
  actionButtonText: string;
  connectOffReason: string | null;
  onAddCredential: () => void;
}) {
  const src = integrationIconSrc(provider);
  const [broken, setBroken] = useState(false);

  return (
    <div className="flex h-14 w-full items-center gap-2.5 rounded-xl bg-surface-hover px-3">
      {broken || !src ? (
        <div
          aria-hidden
          className="flex size-7 shrink-0 items-center justify-center rounded-md bg-surface text-caption leading-inherit font-semibold text-foreground-secondary uppercase"
        >
          {displayName.charAt(0)}
        </div>
      ) : (
        // eslint-disable-next-line @next/next/no-img-element -- remote URL from any host, which next/image would need configured
        <img
          src={src}
          alt=""
          width={28}
          height={28}
          loading="lazy"
          className="size-7 shrink-0 object-contain"
          onError={() => setBroken(true)}
        />
      )}
      <span className="min-w-0 flex-1 truncate text-body leading-5.5 font-medium text-foreground-emphasis">
        {displayName}
      </span>
      <ReadOnlyReasonTooltip reason={connectOffReason}>
        <Button
          variant="primary"
          size="small"
          onClick={onAddCredential}
          disabled={connectOffReason !== null}
          className="shrink-0"
          type="button"
        >
          {actionButtonText}
        </Button>
      </ReadOnlyReasonTooltip>
    </div>
  );
}

type Props = {
  schema: BlockIOCredentialsSubSchema;
  provider: string;
  displayName: string;
  credentials: Credential[];
  /** Every key saved for the provider, to tell a filtered-out key from a deleted one. */
  allProviderCredentials?: Credential[];
  selectedCredential?: CredentialsMetaInput;
  actionButtonText: string;
  /** Why nothing new can be connected now. */
  connectOffReason?: string | null;
  isOptional: boolean;
  showTitle: boolean;
  readOnly: boolean;
  variant: "default" | "node";
  /** List even a single key for the user to pick: the input won't pick it for them. */
  listsSingleKey?: boolean;
  onSelectCredential: (credentialId: string) => void;
  onClearCredential: () => void;
  onAddCredential: () => void;
  onDeleteCredential?: (credential: { id: string; title: string }) => void;
};

export function CredentialsFlatView({
  schema,
  provider,
  displayName,
  credentials,
  allProviderCredentials = [],
  selectedCredential,
  actionButtonText,
  connectOffReason = null,
  isOptional,
  showTitle,
  readOnly,
  variant,
  listsSingleKey = false,
  onSelectCredential,
  onClearCredential,
  onAddCredential,
  onDeleteCredential,
}: Props) {
  const place = useRunPlace();
  const allProviders = useContext(CredentialsProvidersContext);
  // A run's read-only view shows the credential it used, or a deleted marker,
  // never the other keys saved for the provider.
  const used = [...credentials, ...allProviderCredentials].find(
    ({ id }) => id === selectedCredential?.id,
  );
  // It may be a team's, whose list couldn't be read.
  const isDeleted = !used && !allProviders?.[provider]?.hasUnreadShared;
  const shownCredentials: Credential[] =
    readOnly && selectedCredential
      ? [
          used ?? {
            ...selectedCredential,
            title: `${getCredentialDisplayName(selectedCredential, displayName)}${isDeleted ? " (deleted)" : ""}`,
          },
        ]
      : credentials;
  const hasCredentials = shownCredentials.length > 0;
  // Ayrshare has no user-settable credential — provisioning runs on the
  // server after the user clicks the Connect Social Media Accounts
  // button rendered below. Exposing "Add API key" / "Use a new API key"
  // here just confuses users into entering a random key.
  const isManagedOnlyProvider = provider === "ayrshare";
  const showAddAction = !readOnly && !isManagedOnlyProvider;
  const showAyrshareConnect = isManagedOnlyProvider && !readOnly;

  if (place && showAddAction && variant === "default")
    return (
      <RunConnection
        place={place}
        provider={provider}
        serviceName={serviceLabelFromIcon(provider)}
        connections={credentials}
        allConnections={allProviderCredentials}
        types={schema.credentials_types}
        scopes={schema.credentials_scopes}
        selected={selectedCredential}
        isOptional={isOptional}
        onSelect={onSelectCredential}
        onClear={onClearCredential}
        onAdd={onAddCredential}
      />
    );

  return (
    <>
      {showTitle && (
        <div className="mb-2 flex items-center gap-2">
          <Text variant="small" className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1 text-foreground-secondary">
              {displayName} credentials
              {isOptional && (
                <span className="font-normal text-foreground-tertiary">
                  (optional)
                </span>
              )}
              {!isOptional && !selectedCredential && (
                <span className="inline-flex items-center gap-1 text-error-foreground">
                  <Icon aria-hidden icon={Alert02Icon} className="size-3.5" />
                  <span className="font-normal">required</span>
                </span>
              )}
            </span>
          </Text>
          {schema.description && (
            <InformationTooltip description={schema.description} />
          )}
        </div>
      )}

      {hasCredentials ? (
        <>
          {(credentials.length > 1 || isOptional || listsSingleKey) &&
          !readOnly ? (
            <CredentialsSelect
              credentials={credentials}
              provider={provider}
              displayName={displayName}
              selectedCredentials={selectedCredential}
              onSelectCredential={onSelectCredential}
              onClearCredential={onClearCredential}
              readOnly={readOnly}
              allowNone={isOptional}
              variant={variant}
            />
          ) : (
            <div className="mb-4 space-y-2">
              {shownCredentials.map((credential) => (
                <CredentialRow
                  key={credential.id}
                  credential={
                    place && readOnly && used
                      ? {
                          ...credential,
                          title: `${whoseLabel(whoseIs(credential), place)} · ${getCredentialDisplayName(credential, displayName)}`,
                        }
                      : credential
                  }
                  provider={provider}
                  displayName={displayName}
                  onSelect={() => onSelectCredential(credential.id)}
                  onDelete={
                    // The platform's own keys can't be deleted, only replaced.
                    onDeleteCredential &&
                    !credential.is_managed &&
                    !credential.owner_type &&
                    !credential.is_system
                      ? () =>
                          onDeleteCredential({
                            id: credential.id,
                            title: credential.title || credential.id,
                          })
                      : undefined
                  }
                  readOnly={readOnly}
                />
              ))}
            </div>
          )}
          {showAddAction && (
            <ReadOnlyReasonTooltip reason={connectOffReason}>
              <Button
                variant="secondary"
                size="small"
                onClick={onAddCredential}
                disabled={connectOffReason !== null}
                className="w-fit"
                type="button"
              >
                {actionButtonText}
              </Button>
            </ReadOnlyReasonTooltip>
          )}
          {showAyrshareConnect && (
            <AyrshareConnectButton
              className="mt-2"
              offReason={connectOffReason}
            />
          )}
        </>
      ) : showAddAction ? (
        <ProviderConnectRow
          provider={provider}
          displayName={displayName}
          actionButtonText={actionButtonText}
          connectOffReason={connectOffReason}
          onAddCredential={onAddCredential}
        />
      ) : showAyrshareConnect ? (
        <AyrshareConnectButton className="mt-2" offReason={connectOffReason} />
      ) : null}
    </>
  );
}
