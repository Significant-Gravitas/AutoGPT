import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor } from "@testing-library/react";
import { useContext, type ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const { apiMock, errorHandlerMock, isLoggedIn, onFailToastMock, useAuthMock } =
  vi.hoisted(() => {
    const errorHandler = vi.fn();
    return {
      apiMock: {
        listCredentials: vi.fn().mockResolvedValue([]),
        deleteCredentials: vi.fn().mockResolvedValue({ deleted: true }),
        listProviders: vi.fn().mockResolvedValue(["google"]),
        listSystemProviders: vi.fn().mockResolvedValue([]),
      },
      errorHandlerMock: errorHandler,
      isLoggedIn: { value: false },
      onFailToastMock: vi.fn(() => errorHandler),
      useAuthMock: vi.fn(),
    };
  });

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: useAuthMock,
}));

vi.mock("@/lib/autogpt-server-api/context", () => ({
  useBackendAPI: () => apiMock,
}));

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToastOnFail: () => onFailToastMock,
}));

import { useOrgTeamStore } from "@/services/org-team/store";

import CredentialsProvider, {
  CredentialsActionsContext,
  CredentialsLoadFailedContext,
  CredentialsProvidersContext,
  mergePendingCredentials,
} from "../credentials-provider";
import type { CredentialsMetaResponse } from "@/lib/autogpt-server-api";

const queryClient = new QueryClient();

interface Props {
  children: ReactNode;
}

function TestWrapper({ children }: Props) {
  return (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
}

function ProviderState() {
  const providers = useContext(CredentialsProvidersContext);
  return (
    <span data-testid="provider-state">
      {providers === null ? "loading" : Object.keys(providers).join(",")}
    </span>
  );
}

function LoadFailedState() {
  const failed = useContext(CredentialsLoadFailedContext);
  return <span data-testid="load-failed">{failed ? "failed" : "ok"}</span>;
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

/**
 * Exposes `upsert` and the resulting saved-credential ids, so a test can drive
 * the same sequence device auth does: mint a credential outside a list
 * response, then let a reload land.
 */
function UpsertProbe({ provider }: { provider: string }) {
  const providers = useContext(CredentialsProvidersContext);
  const actions = useContext(CredentialsActionsContext);
  const saved = providers?.[provider]?.savedCredentials ?? [];
  return (
    <div>
      <button
        data-testid="do-upsert"
        onClick={() =>
          actions?.upsert(provider, {
            id: "cred-device",
            provider,
            type: "oauth2",
            title: "Device Auth Credential",
          } as never)
        }
      >
        upsert
      </button>
      <button data-testid="do-reload" onClick={() => actions?.reload()}>
        reload
      </button>
      <button
        data-testid="do-delete"
        onClick={() =>
          providers?.[provider]?.deleteCredentials("cred-device", true)
        }
      >
        delete
      </button>
      <span data-testid="saved-ids">{saved.map((c) => c.id).join(",")}</span>
    </div>
  );
}

describe("CredentialsProvider authentication", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    queryClient.clear();
    isLoggedIn.value = false;
    apiMock.listCredentials.mockResolvedValue([]);
    apiMock.listProviders.mockResolvedValue(["google"]);
    apiMock.listSystemProviders.mockResolvedValue([]);
    useAuthMock.mockImplementation(() => ({
      isLoggedIn: isLoggedIn.value,
    }));
  });

  it("waits for authentication before loading protected provider metadata", async () => {
    const view = render(
      <CredentialsProvider>
        <span>app content</span>
      </CredentialsProvider>,
      { wrapper: TestWrapper },
    );

    expect(screen.getByText("app content")).toBeDefined();
    await act(async () => undefined);
    expect(apiMock.listProviders).not.toHaveBeenCalled();
    expect(apiMock.listSystemProviders).not.toHaveBeenCalled();
    expect(errorHandlerMock).not.toHaveBeenCalled();

    isLoggedIn.value = true;
    view.rerender(
      <CredentialsProvider>
        <span>app content</span>
      </CredentialsProvider>,
    );

    await waitFor(() => {
      expect(apiMock.listProviders).toHaveBeenCalledOnce();
      expect(apiMock.listSystemProviders).toHaveBeenCalledOnce();
      expect(apiMock.listCredentials).toHaveBeenCalledOnce();
    });
  });

  it("discards provider metadata that resolves after logout", async () => {
    const providersRequest = deferred<string[]>();
    const systemProvidersRequest = deferred<string[]>();
    apiMock.listProviders.mockReturnValueOnce(providersRequest.promise);
    apiMock.listSystemProviders.mockReturnValueOnce(
      systemProvidersRequest.promise,
    );
    isLoggedIn.value = true;

    const view = render(
      <CredentialsProvider>
        <ProviderState />
      </CredentialsProvider>,
      { wrapper: TestWrapper },
    );

    await waitFor(() => {
      expect(apiMock.listProviders).toHaveBeenCalledOnce();
      expect(apiMock.listSystemProviders).toHaveBeenCalledOnce();
    });

    isLoggedIn.value = false;
    view.rerender(
      <CredentialsProvider>
        <ProviderState />
      </CredentialsProvider>,
    );

    await act(async () => {
      providersRequest.resolve(["google"]);
      systemProvidersRequest.resolve(["google"]);
      await Promise.all([
        providersRequest.promise,
        systemProvidersRequest.promise,
      ]);
    });

    expect(screen.getByTestId("provider-state").textContent).toBe("");
    expect(apiMock.listCredentials).not.toHaveBeenCalled();
  });
});

describe("CredentialsProvider device-auth upserts", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    queryClient.clear();
    isLoggedIn.value = true;
    apiMock.listCredentials.mockResolvedValue([]);
    apiMock.listProviders.mockResolvedValue(["stripe_link"]);
    apiMock.listSystemProviders.mockResolvedValue([]);
    useAuthMock.mockImplementation(() => ({ isLoggedIn: isLoggedIn.value }));
  });

  const deviceCred = {
    id: "cred-device",
    provider: "stripe_link",
    type: "oauth2",
    title: "Device Auth Credential",
  };

  function savedIds() {
    return (screen.getByTestId("saved-ids").textContent ?? "")
      .split(",")
      .filter(Boolean);
  }

  async function mountProbe() {
    const view = render(
      <CredentialsProvider>
        <UpsertProbe provider="stripe_link" />
      </CredentialsProvider>,
      { wrapper: TestWrapper },
    );
    await waitFor(() => expect(apiMock.listCredentials).toHaveBeenCalled());
    return view;
  }

  // The real useAuth is a store subscription, so a login or logout re-renders
  // the provider; the mock only takes effect on the next render.
  function setLoggedIn(view: ReturnType<typeof render>, value: boolean) {
    isLoggedIn.value = value;
    view.rerender(
      <CredentialsProvider>
        <UpsertProbe provider="stripe_link" />
      </CredentialsProvider>,
    );
  }

  /** Click reload and wait for that specific request to have been issued. */
  async function reloadAndSettle() {
    const before = apiMock.listCredentials.mock.calls.length;
    await act(async () => {
      screen.getByTestId("do-reload").click();
    });
    await waitFor(() =>
      expect(apiMock.listCredentials.mock.calls.length).toBeGreaterThan(before),
    );
    // Let the response publish.
    await act(async () => undefined);
  }

  it("survives a reload whose response predates the credential", async () => {
    // The device-auth race: the credential is minted server-side by the poll,
    // and a listCredentials() call that started before it existed resolves
    // afterwards. Publishing that stale response unmodified drops the
    // credential, and useCredentialsInput then tells the user their brand-new
    // connection was removed.
    await mountProbe();

    await act(async () => {
      screen.getByTestId("do-upsert").click();
    });
    expect(savedIds()).toContain("cred-device");

    apiMock.listCredentials.mockResolvedValue([] as never);
    await reloadAndSettle();

    expect(savedIds()).toContain("cred-device");
  });

  it("retires the pending entry once the server returns it", async () => {
    await mountProbe();
    await act(async () => {
      screen.getByTestId("do-upsert").click();
    });

    // Server catches up: present exactly once, not duplicated by the pending copy.
    apiMock.listCredentials.mockResolvedValue([deviceCred] as never);
    await reloadAndSettle();
    expect(savedIds().filter((i) => i === "cred-device")).toHaveLength(1);

    // The proof that it was actually retired rather than merely deduped: a
    // later empty reload must now drop it, because nothing is pending.
    apiMock.listCredentials.mockResolvedValue([] as never);
    await reloadAndSettle();
    expect(savedIds()).not.toContain("cred-device");
  });

  it("does not carry a pending credential across a logout", async () => {
    // pendingUpsertsRef outlives a session unless cleared. Left in place it
    // would be merged into the next user's list on the same mounted provider,
    // exposing the previous account's credential metadata.
    const view = await mountProbe();
    await act(async () => {
      screen.getByTestId("do-upsert").click();
    });
    expect(savedIds()).toContain("cred-device");

    await act(async () => setLoggedIn(view, false));
    await act(async () => {
      screen.getByTestId("do-reload").click();
    });

    await act(async () => setLoggedIn(view, true));
    apiMock.listCredentials.mockResolvedValue([] as never);
    await reloadAndSettle();

    expect(savedIds()).not.toContain("cred-device");
  });

  it("does not resurrect a credential deleted while still pending", async () => {
    await mountProbe();
    await act(async () => {
      screen.getByTestId("do-upsert").click();
    });

    apiMock.deleteCredentials.mockResolvedValue({ deleted: true });
    await act(async () => {
      screen.getByTestId("do-delete").click();
    });

    apiMock.listCredentials.mockResolvedValue([] as never);
    await reloadAndSettle();

    expect(savedIds()).not.toContain("cred-device");
  });

  it("ignores a list response a newer request has superseded", async () => {
    await mountProbe();
    await act(async () => {
      screen.getByTestId("do-upsert").click();
    });

    const stale = deferred<never[]>();
    const fresh = deferred<never[]>();
    apiMock.listCredentials
      .mockReturnValueOnce(stale.promise)
      .mockReturnValueOnce(fresh.promise);

    await act(async () => {
      screen.getByTestId("do-reload").click();
      screen.getByTestId("do-reload").click();
    });

    // The newer request lands first and retires the pending entry. The older
    // one predates the credential, so without the generation guard it
    // republishes a list without it and the connection reads as removed again.
    await act(async () => {
      fresh.resolve([deviceCred] as never);
      await fresh.promise;
    });
    await act(async () => {
      stale.resolve([] as never);
      await stale.promise;
    });

    expect(savedIds()).toContain("cred-device");
  });

  it("keeps the server's copy of a credential it has caught up on", () => {
    // The pending copy is a snapshot from the moment of the upsert; once the
    // server returns the id, its copy carries any change made since.
    const pendingCopy: CredentialsMetaResponse = {
      id: "cred-device",
      provider: "stripe_link",
      type: "oauth2",
      title: "Device Auth Credential",
    };
    const merged = mergePendingCredentials(
      [{ ...pendingCopy, title: "Renamed elsewhere" }],
      [pendingCopy],
    );

    expect(merged).toHaveLength(1);
    expect(merged[0].title).toBe("Renamed elsewhere");
  });
});

describe("the workspace", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    queryClient.clear();
    apiMock.listCredentials.mockResolvedValue([
      { id: "team-key", provider: "google", type: "api_key" },
    ]);
    apiMock.listProviders.mockResolvedValue(["google"]);
    apiMock.listSystemProviders.mockResolvedValue([]);
    useAuthMock.mockReturnValue({ isLoggedIn: true, isUserLoading: false });
  });

  it("is waited for before a signed-in user's keys are read, then read once", async () => {
    useOrgTeamStore.setState({ activeOrgID: null, isLoaded: false });
    render(
      <CredentialsProvider>
        <ProviderState />
        <UpsertProbe provider="google" />
      </CredentialsProvider>,
      { wrapper: TestWrapper },
    );
    await act(async () => undefined);

    expect(screen.getByTestId("provider-state").textContent).toBe("loading");
    expect(apiMock.listProviders).not.toHaveBeenCalled();
    expect(apiMock.listCredentials).not.toHaveBeenCalled();

    // A team organization opens: its keys, never the personal ones first.
    act(() =>
      useOrgTeamStore.setState({ activeOrgID: "org-team", isLoaded: true }),
    );

    await waitFor(() =>
      expect(screen.getByTestId("saved-ids").textContent).toBe("team-key"),
    );
    expect(apiMock.listProviders).toHaveBeenCalledOnce();
    expect(apiMock.listCredentials).toHaveBeenCalledOnce();
    act(() => useOrgTeamStore.setState({ activeOrgID: null }));
  });
});

describe("organization switching", () => {
  it("discards a slow old-org list and pending upserts", async () => {
    vi.clearAllMocks();
    queryClient.clear();
    apiMock.listProviders.mockResolvedValue(["google"]);
    useAuthMock.mockReturnValue({ isLoggedIn: true, isUserLoading: false });
    useOrgTeamStore.setState({ activeOrgID: "org-a", isLoaded: true });
    const oldList = deferred<CredentialsMetaResponse[]>();
    apiMock.listCredentials
      .mockReturnValueOnce(oldList.promise)
      .mockResolvedValue([
        { id: "org-b-key", provider: "google", type: "api_key" },
      ]);
    render(
      <CredentialsProvider>
        <UpsertProbe provider="google" />
      </CredentialsProvider>,
      { wrapper: TestWrapper },
    );
    await waitFor(() => expect(apiMock.listCredentials).toHaveBeenCalled());
    act(() => screen.getByTestId("do-upsert").click());
    act(() => useOrgTeamStore.getState().setActiveOrg("org-b"));
    act(() => useOrgTeamStore.getState().setLoaded(true));
    await waitFor(() =>
      expect(screen.getByTestId("saved-ids").textContent).toContain(
        "org-b-key",
      ),
    );
    await act(async () =>
      oldList.resolve([
        { id: "org-a-key", provider: "google", type: "api_key" },
      ]),
    );
    expect(screen.getByTestId("saved-ids").textContent).not.toContain(
      "org-a-key",
    );
    expect(screen.getByTestId("saved-ids").textContent).not.toContain(
      "cred-device",
    );
    act(() => useOrgTeamStore.setState({ activeOrgID: null }));
  });
});

describe("CredentialsProvider when the saved keys can't be read", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    queryClient.clear();
    isLoggedIn.value = true;
    apiMock.listCredentials.mockResolvedValue([]);
    apiMock.listProviders.mockResolvedValue(["google"]);
    apiMock.listSystemProviders.mockResolvedValue([]);
    useAuthMock.mockImplementation(() => ({
      isLoggedIn: isLoggedIn.value,
    }));
  });

  function renderProvider() {
    render(
      <CredentialsProvider>
        <ProviderState />
        <LoadFailedState />
        <UpsertProbe provider="google" />
      </CredentialsProvider>,
      { wrapper: TestWrapper },
    );
  }

  it("says the keys couldn't be read, and a reload that reads them clears it", async () => {
    apiMock.listCredentials.mockRejectedValueOnce(new Error("down"));
    renderProvider();

    await waitFor(() =>
      expect(screen.getByTestId("load-failed").textContent).toBe("failed"),
    );
    expect(screen.getByTestId("provider-state").textContent).toBe("loading");

    act(() => screen.getByTestId("do-reload").click());

    await waitFor(() =>
      expect(screen.getByTestId("provider-state").textContent).toBe("google"),
    );
    expect(screen.getByTestId("load-failed").textContent).toBe("ok");
  });

  it("forgets a failed read once the user signs out", async () => {
    apiMock.listCredentials.mockRejectedValueOnce(new Error("down"));
    const view = render(
      <CredentialsProvider>
        <LoadFailedState />
      </CredentialsProvider>,
      { wrapper: TestWrapper },
    );
    await waitFor(() =>
      expect(screen.getByTestId("load-failed").textContent).toBe("failed"),
    );

    isLoggedIn.value = false;
    view.rerender(
      <CredentialsProvider>
        <LoadFailedState />
      </CredentialsProvider>,
    );

    await waitFor(() =>
      expect(screen.getByTestId("load-failed").textContent).toBe("ok"),
    );
  });

  it("says so when the providers can't be read, and a reload reads them again", async () => {
    apiMock.listProviders.mockRejectedValueOnce(new Error("down"));
    renderProvider();

    await waitFor(() =>
      expect(screen.getByTestId("load-failed").textContent).toBe("failed"),
    );
    expect(screen.getByTestId("provider-state").textContent).toBe("loading");

    act(() => screen.getByTestId("do-reload").click());

    await waitFor(() =>
      expect(screen.getByTestId("provider-state").textContent).toBe("google"),
    );
    expect(apiMock.listProviders).toHaveBeenCalledTimes(2);
    expect(screen.getByTestId("load-failed").textContent).toBe("ok");
  });
});
