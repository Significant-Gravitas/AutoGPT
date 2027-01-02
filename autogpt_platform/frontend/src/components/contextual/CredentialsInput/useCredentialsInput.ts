import { toastIfConnectPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import useCredentials from "@/hooks/useCredentials";
import { useBackendAPI } from "@/lib/autogpt-server-api/context";
import {
  BlockIOCredentialsSubSchema,
  CredentialsMetaInput,
} from "@/lib/autogpt-server-api/types";
import { toast } from "@/components/molecules/Toast/use-toast";
import { postV2InitiateOauthLoginForAnMcpServer } from "@/app/api/__generated__/endpoints/mcp/mcp";
import { asNotApprovedYet } from "@/lib/mcp-oauth";
import {
  OAUTH_ERROR_FLOW_TIMED_OUT,
  OAUTH_ERROR_POPUP_BLOCKED_NO_TAB,
  openOAuthPopup,
  preOpenOAuthPopup,
} from "@/lib/oauth-popup";
import {
  clearSignInFailure,
  serverNameOf,
  showHandedOverFailure,
  showSignInFailure,
  SIGN_IN_OPENED_IN_TAB,
} from "@/lib/sign-in-failure";
import {
  useConnectionsPlace,
  usePinToConnectionsOrg,
} from "@/providers/agent-credentials/connections-org";
import { pinnedOrgOf } from "@/services/org-team/headers";
import { useReadConnectionsAgain } from "@/providers/agent-credentials/useReadConnectionsAgain";
import { trackCredentialConnectionFailure } from "@/services/credentials/connection-analytics";
import { useEffect, useRef, useState } from "react";
import {
  countSupportedTypes,
  filterSystemCredentials,
  getActionButtonText,
  getMissingScopes,
  getScopeShortfallMessage,
  getSupportedTypes,
  getSystemCredentials,
  isSystemCredential,
  ownBeforeShared,
  processCredentialDeletion,
  resolveActionTarget,
} from "./helpers";
import {
  getAccessLeftNotice,
  getWebhooksLeftNotice,
} from "@/components/contextual/IntegrationsPanel/helpers";

export type CredentialsInputState = ReturnType<typeof useCredentialsInput>;

type Params = {
  schema: BlockIOCredentialsSubSchema;
  selectedCredential?: CredentialsMetaInput;
  onSelectCredential: (newValue?: CredentialsMetaInput) => void;
  /** Called instead of onSelectCredential for a change the input makes by
   *  itself, as when it lets go of a key it can't offer or picks its only key. */
  onAutoSelectCredential?: (newValue?: CredentialsMetaInput) => void;
  siblingInputs?: Record<string, any>;
  onLoaded?: (loaded: boolean) => void;
  readOnly?: boolean;
  isOptional?: boolean;
  autoSelect?: boolean;
};

export function useCredentialsInput({
  schema,
  selectedCredential,
  onSelectCredential,
  onAutoSelectCredential,
  siblingInputs,
  onLoaded,
  readOnly = false,
  isOptional = false,
  autoSelect = true,
}: Params) {
  const selectByItself = onAutoSelectCredential ?? onSelectCredential;
  const [isAPICredentialsModalOpen, setAPICredentialsModalOpen] =
    useState(false);
  const [
    isUserPasswordCredentialsModalOpen,
    setUserPasswordCredentialsModalOpen,
  ] = useState(false);
  const [isHostScopedCredentialsModalOpen, setHostScopedCredentialsModalOpen] =
    useState(false);
  const [isDeviceAuthModalOpen, setDeviceAuthModalOpen] = useState(false);
  const [isCredentialTypeSelectorOpen, setCredentialTypeSelectorOpen] =
    useState(false);
  const [isOAuth2FlowInProgress, setOAuth2FlowInProgress] = useState(false);
  const [oAuthPopupBlocked, setOAuthPopupBlocked] = useState(false);
  const [oAuthError, setOAuthError] = useState<string | null>(null);
  const [removedCredentialTitle, setRemovedCredentialTitle] = useState<
    string | null
  >(null);
  // The key the picker moved to, or none, after letting go of a platform key
  // the block refuses. The notice shows while the field holds it, and goes
  // for good once the field has held it and moved on.
  const [refusedPlatformKeyNotice, setRefusedPlatformKeyNotice] = useState<{
    selectedId: string | undefined;
    reached: boolean;
  } | null>(null);
  const [credentialToDelete, setCredentialToDelete] = useState<{
    id: string;
    title: string;
  } | null>(null);
  const [deleteWarningMessage, setDeleteWarningMessage] = useState<
    string | null
  >(null);

  const api = useBackendAPI(useConnectionsPlace());
  const pin = usePinToConnectionsOrg();
  const readConnectionsAgain = useReadConnectionsAgain();
  const credentials = useCredentials(
    schema,
    siblingInputs,
    selectedCredential?.provider,
  );
  const hasAttemptedAutoSelect = useRef(false);
  const oauthAbortRef = useRef<((reason?: string) => void) | null>(null);
  const oauthFlowIdRef = useRef(0);
  const preOpenedWindowRef = useRef<Window | null>(null);
  const [isDeletingCredential, setIsDeletingCredential] = useState(false);

  // Clean up on unmount
  useEffect(() => {
    return () => {
      // Invalidate any in-flight flow so its continuation bails instead of
      // adopting the window, and close a window pre-opened by a flow that
      // never reached openOAuthPopup (its abort isn't registered yet).
      oauthFlowIdRef.current += 1;
      oauthAbortRef.current?.();
      if (preOpenedWindowRef.current && !preOpenedWindowRef.current.closed) {
        preOpenedWindowRef.current.close();
      }
      preOpenedWindowRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (onLoaded) {
      onLoaded(Boolean(credentials));
    }
  }, [credentials, onLoaded]);

  useEffect(() => {
    if (readOnly) return;
    if (!credentials) return;
    // A block that refuses the platform's shared keys can't run on a system
    // credential, so one it was given is let go like a key that's gone
    const availableCreds = schema.refuses_platform_credentials
      ? filterSystemCredentials(credentials.savedCredentials)
      : credentials.savedCredentials;
    if (
      selectedCredential &&
      selectedCredential.provider !== credentials.provider
    ) {
      selectByItself(undefined);
      hasAttemptedAutoSelect.current = false;
      return;
    }

    if (!selectedCredential) return;
    const stillUsable = availableCreds.some(
      (credential) => credential.id === selectedCredential.id,
    );
    if (stillUsable) return;

    const selectedRecord = credentials.allProviderCredentials.find(
      (credential) => credential.id === selectedCredential.id,
    );
    const stillExists = selectedRecord !== undefined;

    const isDeletingSelected =
      isDeletingCredential && credentialToDelete?.id === selectedCredential.id;
    // It may be the team's, whose list couldn't be read.
    if (!stillExists && credentials.hasUnreadShared && !isDeletingSelected)
      return;
    if (!stillExists && !isDeletingSelected) {
      setRemovedCredentialTitle(
        selectedCredential.title || credentials.providerName,
      );
    }
    // A platform key a refusing block was given gives way to the user's only
    // key, the one an empty field starts on. Passing through "none" would
    // read as the user's own choice to the form around the picker.
    const isRefusedPlatformKey = Boolean(
      selectedRecord &&
        isSystemCredential(selectedRecord) &&
        schema.refuses_platform_credentials,
    );
    const replacement =
      autoSelect && isRefusedPlatformKey && availableCreds.length === 1
        ? availableCreds[0]
        : undefined;
    if (isRefusedPlatformKey) {
      setRefusedPlatformKeyNotice({
        selectedId: replacement?.id,
        reached: false,
      });
    }
    if (replacement) {
      hasAttemptedAutoSelect.current = true;
      selectByItself({
        id: replacement.id,
        type: replacement.type,
        provider: credentials.provider,
        title: replacement.title,
      });
      return;
    }
    selectByItself(undefined);
    hasAttemptedAutoSelect.current = false;
  }, [
    autoSelect,
    credentialToDelete?.id,
    credentials,
    isDeletingCredential,
    selectByItself,
    readOnly,
    schema.refuses_platform_credentials,
    selectedCredential,
  ]);

  useEffect(
    function forgetRefusedKeyNoticeOnceMovedOn() {
      if (!refusedPlatformKeyNotice) return;
      const holdsIt =
        refusedPlatformKeyNotice.selectedId === selectedCredential?.id;
      if (holdsIt && !refusedPlatformKeyNotice.reached) {
        setRefusedPlatformKeyNotice({
          ...refusedPlatformKeyNotice,
          reached: true,
        });
      } else if (!holdsIt && refusedPlatformKeyNotice.reached) {
        setRefusedPlatformKeyNotice(null);
      }
    },
    [refusedPlatformKeyNotice, selectedCredential?.id],
  );

  // Auto-select the first available credential on initial mount
  // Once a user has made a selection, we don't override it
  useEffect(
    function autoSelectCredential() {
      if (readOnly || !autoSelect) return;
      if (!credentials) return;
      if (selectedCredential?.id) return;

      // A block that refuses the platform's shared keys would fail on a
      // system credential, so only the user's own credentials are candidates.
      const savedCreds = ownBeforeShared(
        schema.refuses_platform_credentials
          ? filterSystemCredentials(credentials.savedCredentials)
          : credentials.savedCredentials,
      );
      if (savedCreds.length === 0) return;

      if (hasAttemptedAutoSelect.current) return;
      hasAttemptedAutoSelect.current = true;

      // Auto-select only when there is exactly one saved credential.
      // With multiple options the user must choose — regardless of optional/required.
      if (savedCreds.length > 1) return;

      const cred = savedCreds[0];
      selectByItself({
        id: cred.id,
        type: cred.type,
        provider: credentials.provider,
        title: cred.title,
      });
    },
    [
      credentials,
      selectedCredential?.id,
      readOnly,
      autoSelect,
      isOptional,
      selectByItself,
      schema.refuses_platform_credentials,
    ],
  );

  if (!credentials) {
    return {
      isLoading: true,
    };
  }

  const {
    provider,
    providerName,
    supportsApiKey,
    supportsOAuth2,
    supportsDeviceCode,
    supportsUserPassword,
    supportsHostScoped,
    savedCredentials,
    upgradeableCredentials,
    oAuthCallback,
    mcpOAuthCallback,
    isSystemProvider,
    discriminatorValue,
  } = credentials;

  // Split credentials into user and system. A block that refuses the
  // platform's shared keys isn't offered a system credential.
  const userCredentials = filterSystemCredentials(savedCredentials);
  const systemCredentials = schema.refuses_platform_credentials
    ? []
    : getSystemCredentials(savedCredentials);
  const userUpgradeableCredentials = filterSystemCredentials(
    upgradeableCredentials,
  );

  function handleCredentialChange(newValue?: CredentialsMetaInput) {
    setRemovedCredentialTitle(null);
    setRefusedPlatformKeyNotice(null);
    onSelectCredential(newValue);
  }

  // "None" is the user's choice: a field that started on a key must not
  // pick its only saved key straight back.
  function handleClearCredential() {
    hasAttemptedAutoSelect.current = true;
    handleCredentialChange(undefined);
  }

  async function executeOAuthFlow(credentialID?: string) {
    // Each request goes to the organization that is open as it is sent, or to
    // the one the connections here are of.
    let askedOrgID = pinnedOrgOf(pin());
    let isHandedOver = false;
    setOAuthError(null);
    clearSignInFailure();

    // Abort any previous OAuth flow, and close the window of one that was
    // still initiating (its abort wasn't registered yet, so the abort above
    // can't reach it).
    oauthAbortRef.current?.();
    if (preOpenedWindowRef.current && !preOpenedWindowRef.current.closed) {
      preOpenedWindowRef.current.close();
    }
    preOpenedWindowRef.current = null;

    // Generation marker — lets this flow's continuation detect that it was
    // superseded (new flow, or unmount) while awaiting the login URL.
    // Re-entrancy contract: SUPERSEDE — the newest call wins because it may
    // target a different credential (add account vs scope upgrade).
    // Deliberately different from useOAuthConnect.connect, which BLOCKS
    // re-entry (single flow target). Reconcile the two explicitly if this
    // lifecycle is ever extracted into a shared hook.
    const flowId = ++oauthFlowIdRef.current;

    // Open the sign-in window synchronously, before the first await — iOS
    // Safari discards the tap's user-gesture context at any async break and
    // then blocks every window.open(), including the new-tab fallback.
    const preOpenedWindow = preOpenOAuthPopup();
    preOpenedWindowRef.current = preOpenedWindow;

    // MCP uses dynamic OAuth discovery per server URL
    const isMCP = provider === "mcp" && !!discriminatorValue;
    let usesClientMetadataDocument = false;

    try {
      let login_url: string;
      let state_token: string;
      let cancel_url: string | null | undefined;

      if (isMCP) {
        const mcpLoginResponse = await postV2InitiateOauthLoginForAnMcpServer(
          { server_url: discriminatorValue! },
          pin(),
        );
        if (mcpLoginResponse.status !== 200) throw mcpLoginResponse.data;
        ({ login_url, state_token } = mcpLoginResponse.data);
        usesClientMetadataDocument =
          mcpLoginResponse.data.uses_client_metadata_document === true;
      } else {
        ({ login_url, state_token, cancel_url } = await api.oAuthLogin(
          provider,
          schema.credentials_scopes,
          credentialID,
        ));
      }

      // A newer flow (or an unmount) superseded this one while the login
      // URL was being fetched — the superseding path already closed the
      // pre-opened window; don't adopt it or touch state.
      if (flowId !== oauthFlowIdRef.current) return;

      setOAuth2FlowInProgress(true);
      setOAuthPopupBlocked(false);

      const { promise, cleanup, popupBlocked, fallbackBlocked } =
        openOAuthPopup(login_url, {
          stateToken: state_token,
          cancelUrl: cancel_url,
          preOpenedWindow,
          timeout: provider === "codex" ? 15 * 60 * 1000 : undefined,
          sameOriginFlow: provider === "codex",
          // Always enable BroadcastChannel + localStorage listeners — they are
          // the only path that works when the popup is blocked and we fall back
          // to a new tab (window.opener can be severed by cross-origin COOP).
          useCrossOriginListeners: true,
          acceptMessageTypes: isMCP
            ? ["mcp_oauth_result"]
            : ["oauth_popup_result"],
        });
      // Ownership transferred — the helper closes the window on abort now.
      preOpenedWindowRef.current = null;

      // The blank popup window was rejected by the browser — the helper has
      // already fallen back to opening the login URL in a new tab, but that
      // tab is easy to miss. Track the state so the waiting modal can
      // change its copy and direct the user to the right place, and emit a
      // toast in case they've already dismissed the modal.
      // Skip when the fallback was blocked too — the promise has already
      // rejected and the error below carries the correct retry message.
      if (popupBlocked && !fallbackBlocked) {
        setOAuthPopupBlocked(true);
        toast(SIGN_IN_OPENED_IN_TAB);
      }

      oauthAbortRef.current = cleanup.abort;

      const result = await promise;
      isHandedOver = true;
      askedOrgID = pinnedOrgOf(pin());

      // Exchange code for tokens via the provider (updates credential cache)
      const credentialResult = isMCP
        ? await mcpOAuthCallback(result.code, state_token, result.iss)
        : await oAuthCallback(result.code, result.state);
      clearSignInFailure();

      // Check if the credential's scopes match the required scopes (skip for MCP)
      if (!isMCP) {
        const requiredScopes = schema.credentials_scopes;
        if (requiredScopes && requiredScopes.length > 0) {
          const missingScopes = getMissingScopes(
            requiredScopes,
            credentialResult.scopes,
          );

          if (missingScopes.length > 0) {
            trackCredentialConnectionFailure(
              "credential_scope_shortfall_blocked_selection",
              { provider },
            );
            setOAuthError(getScopeShortfallMessage(missingScopes));
            return;
          }
        }
      }

      handleCredentialChange({
        id: credentialResult.id,
        type: "oauth2",
        title: credentialResult.title,
        provider,
      });
    } catch (error) {
      // Close the dangling about:blank window only while this flow still
      // owns it — i.e. the error occurred before openOAuthPopup adopted the
      // window. After handoff the ref is nulled and the helper closes the
      // window itself on abort, so it's no longer ours to close.
      if (preOpenedWindowRef.current === preOpenedWindow) {
        preOpenedWindowRef.current = null;
        if (preOpenedWindow && !preOpenedWindow.closed) {
          preOpenedWindow.close();
        }
      }
      // A superseded flow must not surface its errors over the newer flow.
      if (flowId !== oauthFlowIdRef.current) return;
      if (toastIfConnectPlanRequired(error, provider, askedOrgID)) return;
      const message = error instanceof Error ? error.message : String(error);
      if (message === OAUTH_ERROR_FLOW_TIMED_OUT) {
        trackCredentialConnectionFailure("credential_oauth_flow_timed_out", {
          provider,
        });
      }
      if (message === OAUTH_ERROR_POPUP_BLOCKED_NO_TAB) {
        trackCredentialConnectionFailure("credential_oauth_popup_blocked", {
          provider,
        });
      }
      const service = isMCP ? serverNameOf(discriminatorValue!) : providerName;
      if (!isHandedOver)
        showSignInFailure(
          usesClientMetadataDocument ? asNotApprovedYet(error) : error,
          service,
          setOAuthError,
        );
      else if (showHandedOverFailure(error, service, setOAuthError))
        readConnectionsAgain();
    } finally {
      // A superseded flow must not tear down the newer flow's state —
      // nulling oauthAbortRef here would orphan the newer popup's abort
      // handler, and resetting the in-progress flag would close its UI.
      if (flowId === oauthFlowIdRef.current) {
        setOAuth2FlowInProgress(false);
        oauthAbortRef.current = null;
      }
    }
  }

  async function handleOAuthLogin() {
    return executeOAuthFlow();
  }

  async function handleScopeUpgrade(credentialID: string) {
    return executeOAuthFlow(credentialID);
  }

  const hasMultipleCredentialTypes =
    countSupportedTypes(
      supportsOAuth2,
      supportsApiKey,
      supportsUserPassword,
      supportsHostScoped,
      supportsDeviceCode,
    ) > 1;

  const supportedTypes = getSupportedTypes(
    supportsOAuth2,
    supportsApiKey,
    supportsUserPassword,
    supportsHostScoped,
    supportsDeviceCode,
  );

  function handleActionButtonClick() {
    const target = resolveActionTarget(
      hasMultipleCredentialTypes,
      supportsOAuth2,
      supportsApiKey,
      supportsUserPassword,
      supportsHostScoped,
      supportsDeviceCode,
    );
    switch (target) {
      case "type_selector":
        setCredentialTypeSelectorOpen(true);
        break;
      case "oauth":
        handleOAuthLogin();
        break;
      case "device_code":
        setDeviceAuthModalOpen(true);
        break;
      case "api_key":
        setAPICredentialsModalOpen(true);
        break;
      case "user_password":
        setUserPasswordCredentialsModalOpen(true);
        break;
      case "host_scoped":
        setHostScopedCredentialsModalOpen(true);
        break;
    }
  }

  function handleCredentialSelect(credentialId: string) {
    const selectedCreds = savedCredentials.find((c) => c.id === credentialId);
    if (selectedCreds) {
      handleCredentialChange({
        id: selectedCreds.id,
        type: selectedCreds.type,
        provider: provider,
        title: selectedCreds.title,
      });
    }
  }

  function cancelOAuthFlow() {
    oauthAbortRef.current?.("canceled");
  }

  function handleDeleteCredential(credential: { id: string; title: string }) {
    setDeleteWarningMessage(null);
    setCredentialToDelete(credential);
  }

  async function handleDeleteConfirm(force: boolean = false) {
    if (
      !credentialToDelete ||
      !credentials ||
      !("deleteCredentials" in credentials)
    )
      return;

    setIsDeletingCredential(true);
    const isDeletingSelected = credentialToDelete.id === selectedCredential?.id;
    if (isDeletingSelected) {
      setRemovedCredentialTitle(null);
    }
    try {
      const state = await processCredentialDeletion(
        credentialToDelete,
        selectedCredential?.id,
        credentials.deleteCredentials,
        force,
      );

      if (state.shouldUnselectCurrent) {
        handleCredentialChange(undefined);
      }
      const accessLeft = state.credentialToDelete
        ? undefined
        : getAccessLeftNotice([provider]);
      const leftBehind = [
        state.webhooksLeft && getWebhooksLeftNotice([provider]),
        accessLeft,
      ].filter(Boolean);
      if (leftBehind.length > 0) {
        toast({
          title: "Disconnected",
          description: leftBehind.join(" "),
          duration: accessLeft ? Infinity : undefined,
        });
      }
      setDeleteWarningMessage(state.warningMessage);
      setCredentialToDelete(state.credentialToDelete);
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Something went wrong";
      toast({
        title: "Failed to delete credential",
        description: message,
        variant: "destructive",
      });
    } finally {
      setIsDeletingCredential(false);
    }
  }

  return {
    isLoading: false as const,
    provider,
    providerName,
    supportsApiKey,
    supportsOAuth2,
    supportsDeviceCode,
    supportsUserPassword,
    supportsHostScoped,
    hasMultipleCredentialTypes,
    supportedTypes,
    isSystemProvider,
    userCredentials,
    systemCredentials,
    allCredentials: savedCredentials,
    // Every key saved for the provider, including the ones the field's type,
    // scope and host filters leave out
    allProviderCredentials: credentials.allProviderCredentials,
    selectedCredential,
    removedCredentialTitle,
    hasRefusedPlatformKey:
      refusedPlatformKeyNotice !== null &&
      refusedPlatformKeyNotice.selectedId === selectedCredential?.id,
    oAuthError,
    isAPICredentialsModalOpen,
    isUserPasswordCredentialsModalOpen,
    isHostScopedCredentialsModalOpen,
    isDeviceAuthModalOpen,
    isCredentialTypeSelectorOpen,
    isOAuth2FlowInProgress,
    oAuthPopupBlocked,
    cancelOAuthFlow,
    credentialToDelete,
    deleteWarningMessage,
    isDeletingCredential,
    actionButtonText: getActionButtonText(
      supportsOAuth2,
      supportsApiKey,
      supportsUserPassword,
      supportsHostScoped,
      userCredentials.length > 0,
      provider,
      supportsDeviceCode,
    ),
    setAPICredentialsModalOpen,
    setUserPasswordCredentialsModalOpen,
    setHostScopedCredentialsModalOpen,
    setDeviceAuthModalOpen,
    setCredentialTypeSelectorOpen,
    setCredentialToDelete,
    handleActionButtonClick,
    handleCredentialSelect,
    handleDeleteCredential,
    handleDeleteConfirm,
    handleOAuthLogin,
    handleScopeUpgrade,
    userUpgradeableCredentials,
    handleCredentialChange,
    handleClearCredential,
    schema,
    siblingInputs,
  };
}
