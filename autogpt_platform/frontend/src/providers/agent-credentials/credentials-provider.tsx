import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";
import { useToastOnFail } from "@/components/molecules/Toast/use-toast";
import type { CredentialsMetaResponse as GeneratedCredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import {
  APIKeyCredentials,
  CredentialsDeleteNeedConfirmationResponse,
  CredentialsDeleteResponse,
  CredentialsMetaResponse,
  CredentialsProviderName,
  HostScopedCredentials,
  UserPasswordCredentials,
} from "@/lib/autogpt-server-api";
import { getGetV1ListCredentialsQueryKey } from "@/app/api/__generated__/endpoints/integrations/integrations";
import {
  postV2ExchangeOauthCodeForMcpTokens,
  postV2StoreABearerTokenForAnMcpServer,
} from "@/app/api/__generated__/endpoints/mcp/mcp";
import { useBackendAPI } from "@/lib/autogpt-server-api/context";
import { ConnectionsOrgContext } from "@/providers/agent-credentials/connections-org";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { invalidateConnectionQueries } from "@/lib/react-query/invalidateConnections";
import { toDisplayName } from "@/providers/agent-credentials/helper";
import { useQueryClient } from "@tanstack/react-query";
import isEqual from "lodash/isEqual";
import {
  createContext,
  type Dispatch,
  type SetStateAction,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  useRef,
} from "react";

type APIKeyCredentialsCreatable = Omit<
  APIKeyCredentials,
  "id" | "provider" | "type"
>;

type UserPasswordCredentialsCreatable = Omit<
  UserPasswordCredentials,
  "id" | "provider" | "type"
>;

type HostScopedCredentialsCreatable = Omit<
  HostScopedCredentials,
  "id" | "provider" | "type"
>;

export type CredentialsProviderData = {
  provider: CredentialsProviderName;
  providerName: string;
  savedCredentials: CredentialsMetaResponse[];
  /** Whether this provider has platform credits available (system credentials) */
  isSystemProvider: boolean;
  /** What a team or the organization has couldn't be read, so one that isn't
   *  among these may still be there. */
  hasUnreadShared?: boolean;
  oAuthCallback: (
    code: string,
    state_token: string,
  ) => Promise<CredentialsMetaResponse>;
  /** MCP-specific OAuth callback that uses dynamic per-server OAuth discovery. */
  mcpOAuthCallback: (
    code: string,
    state_token: string,
    iss?: string,
  ) => Promise<CredentialsMetaResponse>;
  /** Stores a manually entered MCP credential for a server without OAuth. */
  mcpStoreToken: (
    server_url: string,
    token: string,
  ) => Promise<CredentialsMetaResponse>;
  createAPIKeyCredentials: (
    credentials: APIKeyCredentialsCreatable,
  ) => Promise<CredentialsMetaResponse>;
  createUserPasswordCredentials: (
    credentials: UserPasswordCredentialsCreatable,
  ) => Promise<CredentialsMetaResponse>;
  createHostScopedCredentials: (
    credentials: HostScopedCredentialsCreatable,
  ) => Promise<CredentialsMetaResponse>;
  deleteCredentials: (
    id: string,
    force?: boolean,
  ) => Promise<
    CredentialsDeleteResponse | CredentialsDeleteNeedConfirmationResponse
  >;
};

export type CredentialsProvidersContextType = {
  [key in CredentialsProviderName]?: CredentialsProviderData;
};

export const CredentialsProvidersContext =
  createContext<CredentialsProvidersContextType | null>(null);

/**
 * Replace an existing credential entry (matched by id) or append a new one,
 * producing a fresh providers map.  Used by both OAuth callback paths and
 * the "create credential" flows so a scope upgrade doesn't duplicate rows
 * in the sidebar.  Pure so it can be exercised directly in tests without
 * dragging in React state machinery.
 */
export function upsertProviderCredentials(
  prev: CredentialsProvidersContextType | null,
  provider: CredentialsProviderName,
  credentials: CredentialsMetaResponse,
): CredentialsProvidersContextType | null {
  if (!prev || !prev[provider]) return prev;

  const existing = prev[provider].savedCredentials;
  const idx = existing.findIndex((c) => c.id === credentials.id);
  const updated =
    idx >= 0
      ? existing.map((c, i) => (i === idx ? credentials : c))
      : [...existing, credentials];

  return {
    ...prev,
    [provider]: {
      ...prev[provider],
      savedCredentials: updated,
    },
  };
}

/**
 * Append credentials a freshly-loaded list does not carry yet: a
 * `listCredentials()` request already in flight when one is created predates
 * it, and publishing that response unmodified drops it. An id the list does
 * carry needs no pending copy: the caller retires it in the same pass.
 */
export function mergePendingCredentials(
  loaded: CredentialsMetaResponse[],
  pending: CredentialsMetaResponse[] | undefined,
): CredentialsMetaResponse[] {
  if (!pending?.length) return loaded;
  const loadedIds = new Set(loaded.map((c) => c.id));
  return [...loaded, ...pending.filter((c) => !loadedIds.has(c.id))];
}

interface CredentialsActions {
  reload: () => void;
  /**
   * Add a just-created credential without waiting for a re-fetch. A flow that
   * mints one outside this provider (device auth polls the backend directly)
   * must call this, or `useCredentialsInput` reports it as *removed*.
   */
  upsert: (
    provider: CredentialsProviderName,
    credentials: GeneratedCredentialsMetaResponse,
  ) => void;
}

/**
 * Imperative actions on the credentials context.  Split out so the data
 * context can stay read-only for consumers that only render the list —
 * components that need to re-fetch after a side effect (e.g. Ayrshare
 * SSO provisioning a managed cred) opt in explicitly.
 */
export const CredentialsActionsContext =
  createContext<CredentialsActions | null>(null);

/**
 * Whether the saved keys couldn't be read: the last read of them, or of the
 * providers they belong to, failed. `CredentialsProvidersContext` stays null
 * meanwhile, as while they load, and the actions' `reload` reads them again.
 */
export const CredentialsLoadFailedContext = createContext(false);

export default function CredentialsProvider({
  children,
}: {
  children: React.ReactNode;
}) {
  const organizationID = useOrgTeamStore((state) => state.activeOrgID);
  // Rebuilt on an organization switch only: as the workspace first loads, or
  // on sign-in, the app around it must keep its state.
  const switchCount = useOrgTeamStore((state) => state.switchCount);
  return (
    <ScopedCredentialsProvider
      key={switchCount}
      organizationID={organizationID}
    >
      {children}
    </ScopedCredentialsProvider>
  );
}

interface OfOrganizationProps {
  /** Null or undefined while it isn't known. */
  organizationID: string | null | undefined;
  children: React.ReactNode;
}

/** The person's connections in one organization, which needn't be the one that
 *  is open. Where it is, there is nothing to add. What is inside stays as it
 *  is when that changes. */
export function CredentialsOfOrganization({
  organizationID,
  children,
}: OfOrganizationProps) {
  const openOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const outerOrgID = useContext(ConnectionsOrgContext);
  const hereID = outerOrgID ?? openOrgID;
  // A place the person isn't in can't be asked.
  const isTheirs = useOrgTeamStore(({ orgs }) =>
    orgs.some(({ id }) => id === organizationID),
  );
  const isElsewhere =
    !!organizationID && !!hereID && organizationID !== hereID && isTheirs;
  const outerActions = useContext(CredentialsActionsContext);
  const outerLoadFailed = useContext(CredentialsLoadFailedContext);
  const outerProviders = useContext(CredentialsProvidersContext);

  const elsewhereID = isElsewhere ? organizationID : null;
  const [read, setRead] = useState(() => nothingRead(elsewhereID));
  if (read.orgID !== elsewhereID) setRead(nothingRead(elsewhereID));

  return (
    <ConnectionsOrgContext.Provider value={elsewhereID ?? outerOrgID}>
      {/* Beside what is inside, which stays when it comes or goes. */}
      {elsewhereID ? (
        <CredentialsReader
          key={elsewhereID}
          organizationID={elsewhereID}
          setRead={setRead}
        />
      ) : null}
      <CredentialsActionsContext.Provider
        value={elsewhereID ? read.actions : outerActions}
      >
        <CredentialsLoadFailedContext.Provider
          value={elsewhereID ? read.loadFailed : outerLoadFailed}
        >
          <CredentialsProvidersContext.Provider
            value={elsewhereID ? read.providers : outerProviders}
          >
            {children}
          </CredentialsProvidersContext.Provider>
        </CredentialsLoadFailedContext.Provider>
      </CredentialsActionsContext.Provider>
    </ConnectionsOrgContext.Provider>
  );
}

interface ReadElsewhere {
  /** Whose connections these are. */
  orgID: string | null;
  providers: CredentialsProvidersContextType | null;
  loadFailed: boolean;
  actions: CredentialsActions | null;
}

function nothingRead(orgID: string | null): ReadElsewhere {
  return { orgID, providers: null, loadFailed: false, actions: null };
}

interface ReaderProps {
  organizationID: string;
  setRead: Dispatch<SetStateAction<ReadElsewhere>>;
}

/** Keeps to its own organization's: what it began can end after another one's
 *  took the place. */
function CredentialsReader({ organizationID, setRead }: ReaderProps) {
  const change = useCallback(
    (to: (read: ReadElsewhere) => Partial<ReadElsewhere>) =>
      setRead((read) =>
        read.orgID === organizationID ? { ...read, ...to(read) } : read,
      ),
    [organizationID, setRead],
  );
  const setProviders = useCallback(
    (next: SetStateAction<CredentialsProvidersContextType | null>) =>
      change((read) => ({
        providers: typeof next === "function" ? next(read.providers) : next,
      })),
    [change],
  );
  const setLoadFailed = useCallback(
    (loadFailed: boolean) => change(() => ({ loadFailed })),
    [change],
  );
  const actions = useScopedCredentials({
    organizationID,
    setProviders,
    setLoadFailed,
  });
  useEffect(() => change(() => ({ actions })), [change, actions]);
  return null;
}

function ScopedCredentialsProvider({
  children,
  organizationID,
}: {
  children: React.ReactNode;
  organizationID: string | null;
}) {
  const [providers, setProviders] =
    useState<CredentialsProvidersContextType | null>(null);
  const [loadFailed, setLoadFailed] = useState(false);
  const actions = useScopedCredentials({
    organizationID,
    setProviders,
    setLoadFailed,
  });
  return (
    <CredentialsActionsContext.Provider value={actions}>
      <CredentialsLoadFailedContext.Provider value={loadFailed}>
        <CredentialsProvidersContext.Provider value={providers}>
          {children}
        </CredentialsProvidersContext.Provider>
      </CredentialsLoadFailedContext.Provider>
    </CredentialsActionsContext.Provider>
  );
}

interface ScopedCredentialsArgs {
  organizationID: string | null;
  setProviders: Dispatch<
    SetStateAction<CredentialsProvidersContextType | null>
  >;
  setLoadFailed: (loadFailed: boolean) => void;
}

/** Reads the person's connections in one organization and keeps them up to
 *  date, in the state it is given. */
function useScopedCredentials({
  organizationID,
  setProviders,
  setLoadFailed,
}: ScopedCredentialsArgs): CredentialsActions {
  const [providerNames, setProviderNames] = useState<string[]>([]);
  const [systemProviders, setSystemProviders] = useState<Set<string>>(
    new Set(),
  );
  // A failed read of the provider names is read again on the next reload
  const [providerNamesAttempt, setProviderNamesAttempt] = useState(0);
  const providerNamesFailedRef = useRef(false);
  const { isLoggedIn, isUserLoading } = useAuth();
  // Credentials belong to a workspace, so a signed-in user's are read once it
  // has loaded: read earlier, an organization would show personal ones first.
  const isWorkspaceLoaded = useOrgTeamStore(isWorkspaceOpen);
  const api = useBackendAPI({ organizationId: organizationID, teamId: null });
  const onFailToast = useToastOnFail();
  const queryClient = useQueryClient();

  // Held until a load returns them: the store can still be null when the upsert
  // lands, and an in-flight list can resolve with a list that predates it.
  const pendingUpsertsRef = useRef<
    Partial<Record<CredentialsProviderName, CredentialsMetaResponse[]>>
  >({});
  // Only the newest list request may publish or retire; an older one can
  // resolve last with a response that predates an upsert.
  const loadGenerationRef = useRef(0);
  // The newest of them that was answered, or a deletion, which says as much.
  const lastReadRef = useRef(0);
  // The handlers the published provider entries close over. A load may keep an
  // entry whose credentials did not change only while these are the same, so
  // a reused entry never calls a stale handler.
  const entryHandlersRef = useRef<unknown[]>([]);

  // Settings → Integrations and the chat connection lists read the user's
  // credentials through React Query, which keeps them fresh for a minute. A
  // credential added or removed here, in a workflow step's credentials field,
  // has to mark them stale, or they show the old set until their stale time
  // runs out.
  const refreshConnectionLists = useCallback(() => {
    void invalidateConnectionQueries(queryClient);
  }, [queryClient]);

  const upsertCredentials = useCallback(
    (
      provider: CredentialsProviderName,
      credentials: CredentialsMetaResponse,
    ) => {
      const pending = pendingUpsertsRef.current[provider] ?? [];
      pendingUpsertsRef.current[provider] = [
        ...pending.filter(
          (c: CredentialsMetaResponse) => c.id !== credentials.id,
        ),
        credentials,
      ];
      setProviders((prev) =>
        upsertProviderCredentials(prev, provider, credentials),
      );
    },
    [setProviders],
  );

  /**
   * Upsert a credential straight off the API. The generated model marks several
   * fields nullable where the store's model uses `undefined`.
   */
  const upsertFromApi = useCallback(
    (
      provider: CredentialsProviderName,
      credentials: GeneratedCredentialsMetaResponse,
    ) => {
      upsertCredentials(provider, {
        ...credentials,
        title: credentials.title ?? undefined,
        scopes: credentials.scopes ?? undefined,
        username: credentials.username ?? undefined,
        host: credentials.host ?? undefined,
      } as CredentialsMetaResponse);
    },
    [upsertCredentials],
  );

  /** Adds what a sign-in made, where the person's list has it. A list that
   *  can't be read doesn't undo it: it is shown until the next one decides,
   *  and not where a later one has decided already. */
  const addIfListed = useCallback(
    async (
      provider: CredentialsProviderName,
      credentials: CredentialsMetaResponse,
    ) => {
      const generation = loadGenerationRef.current;
      try {
        const saved = await api.listCredentials();
        if (!saved.some(({ id }) => id === credentials.id)) return;
        upsertCredentials(provider, credentials);
      } catch {
        if (lastReadRef.current > generation) return;
        setProviders((prev) =>
          upsertProviderCredentials(prev, provider, credentials),
        );
      }
      refreshConnectionLists();
    },
    [api, setProviders, upsertCredentials, refreshConnectionLists],
  );

  /** Wraps `BackendAPI.oAuthCallback`, and adds the result to the internal
   *  credentials store. Whoever calls it says what went wrong. */
  const oAuthCallback = useCallback(
    async (
      provider: CredentialsProviderName,
      code: string,
      state_token: string,
    ): Promise<CredentialsMetaResponse> => {
      const credsMeta = await api.oAuthCallback(provider, code, state_token);
      await addIfListed(provider, credsMeta);
      return credsMeta;
    },
    [api, addIfListed],
  );

  /** Exchanges an MCP OAuth code for tokens and adds the result to the internal
   *  credentials store. Whoever calls it says what went wrong. */
  const mcpOAuthCallback = useCallback(
    async (
      code: string,
      state_token: string,
      iss?: string,
    ): Promise<CredentialsMetaResponse> => {
      const response = await postV2ExchangeOauthCodeForMcpTokens(
        {
          code,
          state_token,
          iss,
        },
        { headers: { "X-Org-Id": organizationID ?? "", "X-Team-Id": "" } },
      );
      if (response.status !== 200) throw response.data;
      const credsMeta: CredentialsMetaResponse = {
        ...response.data,
        title: response.data.title ?? undefined,
        scopes: response.data.scopes ?? undefined,
        username: response.data.username ?? undefined,
        host: response.data.host ?? undefined,
      };
      await addIfListed("mcp", credsMeta);
      return credsMeta;
    },
    [addIfListed, organizationID],
  );

  /** Stores a manual MCP credential, and adds the result to the internal credentials store. */
  const mcpStoreToken = useCallback(
    async (
      server_url: string,
      token: string,
    ): Promise<CredentialsMetaResponse> => {
      const response = await postV2StoreABearerTokenForAnMcpServer(
        {
          server_url,
          token,
        },
        { headers: { "X-Org-Id": organizationID ?? "", "X-Team-Id": "" } },
      );
      if (response.status !== 200) throw response.data;
      const credsMeta: CredentialsMetaResponse = {
        ...response.data,
        title: response.data.title ?? undefined,
        scopes: response.data.scopes ?? undefined,
        username: response.data.username ?? undefined,
        host: response.data.host ?? undefined,
      };
      upsertCredentials("mcp", credsMeta);
      refreshConnectionLists();
      return credsMeta;
    },
    [upsertCredentials, refreshConnectionLists, organizationID],
  );

  /** Wraps `BackendAPI.createAPIKeyCredentials`, and adds the result to the internal credentials store. */
  const createAPIKeyCredentials = useCallback(
    async (
      provider: CredentialsProviderName,
      credentials: APIKeyCredentialsCreatable,
    ): Promise<CredentialsMetaResponse> => {
      try {
        const credsMeta = await api.createAPIKeyCredentials({
          provider,
          ...credentials,
        });
        upsertCredentials(provider, credsMeta);
        refreshConnectionLists();
        return credsMeta;
      } catch (error) {
        onFailToast("create API key credentials")(error);
        throw error;
      }
    },
    [api, upsertCredentials, refreshConnectionLists, onFailToast],
  );

  /** Wraps `BackendAPI.createUserPasswordCredentials`, and adds the result to the internal credentials store. */
  const createUserPasswordCredentials = useCallback(
    async (
      provider: CredentialsProviderName,
      credentials: UserPasswordCredentialsCreatable,
    ): Promise<CredentialsMetaResponse> => {
      try {
        const credsMeta = await api.createUserPasswordCredentials({
          provider,
          ...credentials,
        });
        upsertCredentials(provider, credsMeta);
        refreshConnectionLists();
        return credsMeta;
      } catch (error) {
        onFailToast("create user/password credentials")(error);
        throw error;
      }
    },
    [api, upsertCredentials, refreshConnectionLists, onFailToast],
  );

  /** Wraps `BackendAPI.createHostScopedCredentials`, and adds the result to the internal credentials store. */
  const createHostScopedCredentials = useCallback(
    async (
      provider: CredentialsProviderName,
      credentials: HostScopedCredentialsCreatable,
    ): Promise<CredentialsMetaResponse> => {
      try {
        const credsMeta = await api.createHostScopedCredentials({
          provider,
          ...credentials,
        });
        upsertCredentials(provider, credsMeta);
        refreshConnectionLists();
        return credsMeta;
      } catch (error) {
        onFailToast("create host-scoped credentials")(error);
        throw error;
      }
    },
    [api, upsertCredentials, refreshConnectionLists, onFailToast],
  );

  /** Wraps `BackendAPI.deleteCredentials`, and removes the credentials from the internal store. */
  const deleteCredentials = useCallback(
    async (
      provider: CredentialsProviderName,
      id: string,
      force: boolean = false,
    ): Promise<
      CredentialsDeleteResponse | CredentialsDeleteNeedConfirmationResponse
    > => {
      try {
        const result = await api.deleteCredentials(provider, id, force);
        if (!result.deleted) {
          return result;
        }
        // A list request that started before the delete would otherwise
        // resolve afterwards with the deleted credential and republish it.
        lastReadRef.current = loadGenerationRef.current += 1;
        // A credential deleted while still pending would otherwise be merged
        // straight back into the picker by the next load.
        const pendingForProvider = pendingUpsertsRef.current[provider];
        if (pendingForProvider?.length) {
          const kept = pendingForProvider.filter(
            (c: CredentialsMetaResponse) => c.id !== id,
          );
          if (kept.length) {
            pendingUpsertsRef.current[provider] = kept;
          } else {
            delete pendingUpsertsRef.current[provider];
          }
        }
        setProviders((prev) => {
          if (!prev || !prev[provider]) return prev;

          return {
            ...prev,
            [provider]: {
              ...prev[provider]!,
              savedCredentials: prev[provider]!.savedCredentials.filter(
                (cred) => cred.id !== id,
              ),
            },
          };
        });
        refreshConnectionLists();
        return result;
      } catch (error) {
        onFailToast("delete credentials")(error);
        throw error;
      }
    },
    [api, setProviders, refreshConnectionLists, onFailToast],
  );

  const loadCredentials = useCallback(() => {
    if (!isLoggedIn) {
      // Left in place these would be merged into the *next* user's list,
      // exposing the previous account's credential metadata.
      pendingUpsertsRef.current = {};
      // Retire any in-flight request so its response cannot publish over the
      // logged-out state.
      loadGenerationRef.current += 1;
    }
    if (!isLoggedIn || !isWorkspaceLoaded || providerNames.length === 0) {
      // null is the sole "still loading" sentinel; an empty object means
      // "loaded, and this user has no providers". Keeping those distinct
      // matters because consumers render an unavailable state from the
      // latter, and showing that to an entitled user is wrong.
      //
      // Logged out, once auth has settled: genuinely empty. isLoggedIn is
      // false while the auth store initializes too, hence the isUserLoading
      // guard — without it a logged-in user briefly gets the empty map.
      if (!isUserLoading && !isLoggedIn) {
        setProviders({});
        return;
      }
      // Logged in but the workspace or the provider names haven't arrived
      // yet. If a previous logout left the empty map published, clear it back
      // to null so this reads as loading rather than "nothing is available to
      // you".
      if (isLoggedIn) setProviders(null);
      return;
    }

    const generation = ++loadGenerationRef.current;
    setLoadFailed(false);

    api
      .listCredentials()
      .then((response) => {
        // Stale: publishing would overwrite fresher state, and retiring from
        // it would strand credentials the newer response has not returned.
        if (generation !== loadGenerationRef.current) return;
        lastReadRef.current = generation;
        const credentialsByProvider = response.reduce(
          (acc, cred) => {
            if (!acc[cred.provider]) {
              acc[cred.provider] = [];
            }
            acc[cred.provider].push(cred);
            return acc;
          },
          {} as Record<CredentialsProviderName, CredentialsMetaResponse[]>,
        );

        const entryHandlers = [
          oAuthCallback,
          mcpOAuthCallback,
          mcpStoreToken,
          createAPIKeyCredentials,
          createUserPasswordCredentials,
          createHostScopedCredentials,
          deleteCredentials,
        ];
        const canReuseEntries = isEqual(
          entryHandlersRef.current,
          entryHandlers,
        );
        entryHandlersRef.current = entryHandlers;

        setProviders((prev) => {
          const loadedEntries = Object.fromEntries(
            providerNames.map((provider) => {
              const loaded = credentialsByProvider[provider] ?? [];
              const pending = pendingUpsertsRef.current[provider];
              // One predicate drives both the merge and the retirement: an id
              // the server returned is caught up, so its pending copy is
              // neither merged in nor kept.
              const loadedIds = new Set(
                loaded.map((c: CredentialsMetaResponse) => c.id),
              );
              const stillPending = pending?.filter(
                (c: CredentialsMetaResponse) => !loadedIds.has(c.id),
              );
              const providerCredentials = mergePendingCredentials(
                loaded,
                stillPending,
              );
              if (pending?.length) {
                if (stillPending?.length) {
                  pendingUpsertsRef.current[provider] = stillPending;
                } else {
                  delete pendingUpsertsRef.current[provider];
                }
              }

              // Every invalidate/success refetch lands here; an entry that did
              // not change keeps its identity so consumers skip a re-render.
              const isSystemProvider = systemProviders.has(provider);
              const existing = prev?.[provider];
              if (
                canReuseEntries &&
                existing &&
                existing.isSystemProvider === isSystemProvider &&
                isEqual(existing.savedCredentials, providerCredentials)
              ) {
                return [provider, existing];
              }

              return [
                provider,
                {
                  provider,
                  providerName: toDisplayName(provider),
                  savedCredentials: providerCredentials,
                  isSystemProvider,
                  oAuthCallback: (code: string, state_token: string) =>
                    oAuthCallback(provider, code, state_token),
                  mcpOAuthCallback,
                  mcpStoreToken,
                  createAPIKeyCredentials: (
                    credentials: APIKeyCredentialsCreatable,
                  ) => createAPIKeyCredentials(provider, credentials),
                  createUserPasswordCredentials: (
                    credentials: UserPasswordCredentialsCreatable,
                  ) => createUserPasswordCredentials(provider, credentials),
                  createHostScopedCredentials: (
                    credentials: HostScopedCredentialsCreatable,
                  ) => createHostScopedCredentials(provider, credentials),
                  deleteCredentials: (id: string, force: boolean = false) =>
                    deleteCredentials(provider, id, force),
                } satisfies CredentialsProviderData,
              ];
            }),
          );
          const unchanged =
            prev !== null &&
            Object.entries(loadedEntries).every(
              ([provider, entry]) =>
                prev[provider as CredentialsProviderName] === entry,
            );
          return unchanged ? prev : { ...prev, ...loadedEntries };
        });
      })
      .catch((error) => {
        if (generation === loadGenerationRef.current) setLoadFailed(true);
        onFailToast("load credentials")(error);
      });
  }, [
    api,
    isLoggedIn,
    isUserLoading,
    isWorkspaceLoaded,
    providerNames,
    systemProviders,
    createAPIKeyCredentials,
    createUserPasswordCredentials,
    createHostScopedCredentials,
    deleteCredentials,
    oAuthCallback,
    mcpOAuthCallback,
    mcpStoreToken,
    onFailToast,
    setLoadFailed,
    setProviders,
  ]);

  // Fetch provider names and system providers after authentication
  useEffect(() => {
    if (!isLoggedIn) {
      setProviderNames([]);
      setSystemProviders(new Set());
      // A failure belongs to the account that saw it
      providerNamesFailedRef.current = false;
      setLoadFailed(false);
      return;
    }
    if (!isWorkspaceLoaded) return;

    let isCurrent = true;
    providerNamesFailedRef.current = false;
    setLoadFailed(false);
    Promise.all([api.listProviders(), api.listSystemProviders()])
      .then(([names, systemList]) => {
        if (!isCurrent) return;
        setProviderNames(names);
        setSystemProviders(new Set(systemList));
      })
      .catch((error) => {
        if (!isCurrent) return;
        providerNamesFailedRef.current = true;
        setLoadFailed(true);
        onFailToast("Load provider names")(error);
      });

    return () => {
      isCurrent = false;
    };
  }, [
    api,
    isLoggedIn,
    isWorkspaceLoaded,
    onFailToast,
    providerNamesAttempt,
    setLoadFailed,
  ]);

  useEffect(() => {
    loadCredentials();
  }, [loadCredentials]);

  // Keep the in-memory provider state in sync with React Query: any code that
  // invalidates the credentials list query (e.g. settings v2 create/delete
  // flows using generated hooks) will trigger a reload here, so the builder
  // never sees stale credentials without callers having to opt in.
  //
  useEffect(() => {
    const targetKey = getGetV1ListCredentialsQueryKey()[0];
    const unsubscribe = queryClient.getQueryCache().subscribe((event) => {
      if (event.query.queryKey[0] !== targetKey) return;
      if (event.type !== "updated") return;
      const actionType = event.action.type;
      if (actionType === "invalidate" || actionType === "success") {
        loadCredentials();
      }
    });
    return unsubscribe;
  }, [queryClient, loadCredentials]);

  const reload = useCallback(() => {
    if (providerNamesFailedRef.current) {
      setProviderNamesAttempt((attempt) => attempt + 1);
    } else {
      loadCredentials();
    }
  }, [loadCredentials]);

  // What is still on its way when this goes isn't wanted any more.
  useEffect(
    () => () => {
      loadGenerationRef.current += 1;
    },
    [],
  );

  return useMemo(
    () => ({ reload, upsert: upsertFromApi }),
    [reload, upsertFromApi],
  );
}
