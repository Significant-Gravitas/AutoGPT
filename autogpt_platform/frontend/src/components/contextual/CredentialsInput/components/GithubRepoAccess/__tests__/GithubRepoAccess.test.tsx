import { cleanup, render, screen } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { GithubRepoAccess } from "../GithubRepoAccess";

vi.mock("@/app/api/__generated__/endpoints/integrations/integrations", () => ({
  useGetV1ListGithubInstallations: vi.fn(),
}));

import { useGetV1ListGithubInstallations } from "@/app/api/__generated__/endpoints/integrations/integrations";

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

type Installations = {
  install_url: string | null;
  is_app_connection: boolean;
  installations: {
    id: number;
    account: string;
    repository_selection: string;
  }[];
};

// The hook is given `select: okData`, so the data the component sees is the
// response body; this applies the same select to a 200 response.
function respondWith(
  body: Installations | undefined,
  status = 200,
  extra: { isError?: boolean; error?: Error; refetch?: () => void } = {},
) {
  vi.mocked(useGetV1ListGithubInstallations).mockImplementation(((
    _id: string,
    options?: { query?: { select?: (r: unknown) => unknown } },
  ) => ({
    data: body ? options?.query?.select?.({ status, data: body }) : undefined,
    isError: extra.isError ?? false,
    error: extra.error,
    refetch: extra.refetch ?? vi.fn(),
  })) as never);
}

function renderIt() {
  return render(
    <QueryClientProvider client={new QueryClient()}>
      <GithubRepoAccess credentialId="cred-1" />
    </QueryClientProvider>,
  );
}

describe("GithubRepoAccess", () => {
  it("looks again when the user comes back from installing the app", () => {
    const refetch = vi.fn();
    respondWith(undefined, 200, { refetch });
    renderIt();
    const options = vi.mocked(useGetV1ListGithubInstallations).mock
      .calls[0][1] as { query?: { refetchOnWindowFocus?: unknown } };
    // The focus listener is the only refetch on a tab switch.
    expect(options.query?.refetchOnWindowFocus).toBe(false);
    window.dispatchEvent(new Event("focus"));
    expect(refetch).toHaveBeenCalled();
  });

  it("links to the install page and lists where the app is installed", () => {
    respondWith({
      install_url: "https://github.com/apps/my-app/installations/new",
      is_app_connection: true,
      installations: [
        { id: 1, account: "acme", repository_selection: "selected" },
        { id: 2, account: "bill", repository_selection: "all" },
      ],
    });
    renderIt();

    expect(
      screen.getByText(/acme \(chosen repos\), bill \(all repos\)/),
    ).toBeDefined();
    expect(
      screen
        .getByRole("link", { name: /Choose which repos it can reach/ })
        .getAttribute("href"),
    ).toBe("https://github.com/apps/my-app/installations/new");
  });

  it("says the app has no repos yet when it isn't installed anywhere", () => {
    respondWith({
      install_url: "https://github.com/apps/my-app/installations/new",
      is_app_connection: true,
      installations: [],
    });
    renderIt();

    expect(screen.getByText(/isn't installed on any repo yet/)).toBeDefined();
    expect(
      screen.getByRole("link", { name: /Choose repos to give it/ }),
    ).toBeDefined();
  });

  it("renders nothing for a personal token or an OAuth App", () => {
    respondWith({
      install_url: "https://github.com/apps/my-app/installations/new",
      is_app_connection: false,
      installations: [],
    });
    const { container } = renderIt();
    expect(container.innerHTML).toBe("");
  });

  it("renders nothing when the server has no GitHub App set up", () => {
    respondWith({
      install_url: null,
      is_app_connection: true,
      installations: [],
    });
    const { container } = renderIt();
    expect(container.innerHTML).toBe("");
  });

  it("renders nothing when GitHub can't be reached", () => {
    respondWith(undefined);
    const { container } = renderIt();
    expect(container.innerHTML).toBe("");
  });

  it("hides a failed refresh for a connection that is not a GitHub App one", () => {
    respondWith(
      { install_url: null, is_app_connection: false, installations: [] },
      200,
      { isError: true, error: new Error("GitHub refused this connection") },
    );
    const { container } = renderIt();
    expect(container.innerHTML).toBe("");
  });

  it("keeps a failed refresh visible for an App connection", () => {
    respondWith(
      {
        install_url: "https://github.com/apps/my-app/installations/new",
        is_app_connection: true,
        installations: [],
      },
      200,
      { isError: true, error: new Error("GitHub refused this connection") },
    );
    renderIt();
    expect(screen.getByText(/GitHub refused this connection/)).toBeDefined();
  });

  it("renders nothing when the plan check refuses before the connection is known", () => {
    respondWith(undefined, 200, {
      isError: true,
      error: new ApiError("A subscription is required", 402, {}),
    });
    const { container } = renderIt();
    expect(container.innerHTML).toBe("");
  });

  it("shows a lookup error and lets the user retry", () => {
    const refetch = vi.fn();
    respondWith(undefined, 200, {
      isError: true,
      error: new Error("GitHub refused this connection"),
      refetch,
    });
    renderIt();
    expect(screen.getByText(/GitHub refused this connection/)).toBeDefined();
    screen.getByRole("button", { name: /try again/i }).click();
    expect(refetch).toHaveBeenCalled();
  });
});
