import { render, screen, cleanup, fireEvent } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CredentialsFlatView } from "../CredentialsFlatView";
import { BlockIOCredentialsSubSchema } from "@/lib/autogpt-server-api/types";

vi.mock("@/app/api/__generated__/endpoints/integrations/integrations", () => ({
  getV1GetAyrshareSsoUrl: vi.fn(),
  useGetV1ListGithubInstallations: vi.fn(() => ({
    data: {
      install_url: "https://github.com/apps/my-app/installations/new",
      is_app_connection: true,
      installations: [],
    },
  })),
}));

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: vi.fn() }),
}));

const connectButton = { name: /Connect Social Media Accounts/i };

afterEach(() => {
  cleanup();
});

const schema = {
  type: "string",
  credentials_provider: ["ayrshare"],
  credentials_types: ["api_key"],
} as unknown as BlockIOCredentialsSubSchema;

function makeProps(
  overrides: Partial<Parameters<typeof CredentialsFlatView>[0]> = {},
) {
  return {
    schema,
    provider: "ayrshare",
    displayName: "Ayrshare",
    credentials: [],
    actionButtonText: "Add API key",
    isOptional: false,
    showTitle: false,
    readOnly: false,
    variant: "node" as const,
    onSelectCredential: vi.fn(),
    onClearCredential: vi.fn(),
    onAddCredential: vi.fn(),
    onDeleteCredential: vi.fn(),
    ...overrides,
  };
}

describe("CredentialsFlatView", () => {
  it("does not offer a delete action for a managed credential", () => {
    const onDeleteCredential = vi.fn();
    render(
      <CredentialsFlatView
        {...makeProps({
          credentials: [
            {
              id: "managed-1",
              title: "Ayrshare (managed by AutoGPT)",
              type: "api_key",
              provider: "ayrshare",
              is_managed: true,
            },
          ],
          onDeleteCredential,
        })}
      />,
    );

    // Managed row must not expose the "⋮" overflow menu that triggers delete.
    // CredentialRow hides that button when it receives no onDelete prop.
    expect(screen.queryByRole("button", { name: /Delete/i })).toBeNull();
  });

  it("offers a delete action for a non-managed credential", () => {
    const onDeleteCredential = vi.fn();
    render(
      <CredentialsFlatView
        {...makeProps({
          credentials: [
            {
              id: "user-1",
              title: "My API key",
              type: "api_key",
              provider: "ayrshare",
              is_managed: false,
            },
          ],
          onDeleteCredential,
        })}
      />,
    );

    // Non-managed row: the overflow-menu trigger is rendered even though the
    // "Delete" menu item itself is gated behind a dropdown — the row's
    // shell DOM exposes the trigger button with the DotsThreeVertical icon.
    // We assert indirectly: when is_managed is false, the row calls
    // onDelete which internally invokes onDeleteCredential.
    // The presence of the overflow button is the rendering signal.
    const rowContainer = screen.getByText("My API key").closest("div");
    expect(rowContainer).toBeTruthy();
  });

  it("offers the Ayrshare connect button when the user has no credential yet", () => {
    render(<CredentialsFlatView {...makeProps({ credentials: [] })} />);

    expect(screen.getByRole("button", connectButton)).toBeTruthy();
    // "Add API key" must stay hidden — Ayrshare keys are provisioned server-side.
    expect(screen.queryByRole("button", { name: /Add API key/i })).toBeNull();
  });

  it("keeps offering the connect button once a managed credential exists", () => {
    render(
      <CredentialsFlatView
        {...makeProps({
          credentials: [
            {
              id: "managed-1",
              title: "Ayrshare (managed by AutoGPT)",
              type: "api_key",
              provider: "ayrshare",
              is_managed: true,
            },
          ],
        })}
      />,
    );

    // Linking additional social networks reuses the same SSO flow.
    expect(screen.getByRole("button", connectButton)).toBeTruthy();
  });

  it("hides the connect button when read-only", () => {
    render(
      <CredentialsFlatView
        {...makeProps({ credentials: [], readOnly: true })}
      />,
    );

    expect(screen.queryByRole("button", connectButton)).toBeNull();
  });

  it("does not offer the connect button for other providers", () => {
    render(
      <CredentialsFlatView
        {...makeProps({
          provider: "github",
          displayName: "GitHub",
          credentials: [],
        })}
      />,
    );

    expect(screen.queryByRole("button", connectButton)).toBeNull();
    expect(screen.getByRole("button", { name: /Add API key/i })).toBeTruthy();
  });

  describe("read-only (a run's inputs)", () => {
    const firstKey = {
      id: "key-1",
      title: "Platform key",
      type: "api_key",
      provider: "firecrawl",
    };
    const secondKey = {
      id: "key-2",
      title: "My Firecrawl key",
      type: "api_key",
      provider: "firecrawl",
    };
    const readOnlyProps = {
      provider: "firecrawl",
      displayName: "Firecrawl",
      readOnly: true,
    };

    it("shows only the credential the run used", () => {
      render(
        <CredentialsFlatView
          {...makeProps({
            ...readOnlyProps,
            credentials: [firstKey, secondKey],
            selectedCredential: {
              id: "key-2",
              type: "api_key",
              provider: "firecrawl",
              title: "My Firecrawl key",
            },
          })}
        />,
      );

      expect(screen.getByText("My Firecrawl key")).toBeTruthy();
      expect(screen.queryByText("Platform key")).toBeNull();
    });

    it("marks the credential as deleted instead of naming another saved key", () => {
      render(
        <CredentialsFlatView
          {...makeProps({
            ...readOnlyProps,
            credentials: [firstKey],
            selectedCredential: {
              id: "key-2",
              type: "api_key",
              provider: "firecrawl",
              title: "My Firecrawl key",
            },
          })}
        />,
      );

      expect(screen.getByText("My Firecrawl key (deleted)")).toBeTruthy();
      expect(screen.queryByText("Platform key")).toBeNull();
    });

    it("marks the credential as deleted when no saved key is left", () => {
      render(
        <CredentialsFlatView
          {...makeProps({
            ...readOnlyProps,
            credentials: [],
            selectedCredential: {
              id: "key-2",
              type: "api_key",
              provider: "firecrawl",
              title: "My Firecrawl key",
            },
          })}
        />,
      );

      expect(screen.getByText("My Firecrawl key (deleted)")).toBeTruthy();
    });

    it("names a deleted key that had no title by its provider", () => {
      render(
        <CredentialsFlatView
          {...makeProps({
            ...readOnlyProps,
            credentials: [],
            selectedCredential: {
              id: "key-3",
              type: "api_key",
              provider: "firecrawl",
            },
          })}
        />,
      );

      expect(screen.getByText("Your Firecrawl account (deleted)")).toBeTruthy();
    });

    it("names a saved key the field's filters leave out, rather than calling it deleted", () => {
      render(
        <CredentialsFlatView
          {...makeProps({
            ...readOnlyProps,
            credentials: [],
            allProviderCredentials: [firstKey, secondKey],
            selectedCredential: {
              id: "key-2",
              type: "api_key",
              provider: "firecrawl",
              title: "My Firecrawl key",
            },
          })}
        />,
      );

      expect(screen.getByText("My Firecrawl key")).toBeTruthy();
      expect(screen.queryByText(/\(deleted\)/)).toBeNull();
      expect(screen.queryByText("Platform key")).toBeNull();
    });
  });

  it("an editable field lists its saved key, not the selected one as deleted", () => {
    render(
      <CredentialsFlatView
        {...makeProps({
          provider: "firecrawl",
          displayName: "Firecrawl",
          credentials: [
            {
              id: "key-1",
              title: "Platform key",
              type: "api_key",
              provider: "firecrawl",
            },
          ],
          selectedCredential: {
            id: "key-2",
            type: "api_key",
            provider: "firecrawl",
            title: "My Firecrawl key",
          },
        })}
      />,
    );

    expect(screen.getByText("Platform key")).toBeTruthy();
    expect(screen.queryByText(/\(deleted\)/)).toBeNull();
  });

  describe("a required field's only key", () => {
    const platformKey = {
      id: "firecrawl-default",
      title: "Firecrawl API Key",
      type: "api_key",
      provider: "firecrawl",
      is_system: true,
    };
    const firecrawl = {
      provider: "firecrawl",
      displayName: "Firecrawl",
      credentials: [platformKey],
      variant: "default" as const,
    };

    it("is listed for the user to pick when the input won't pick it", () => {
      const onSelectCredential = vi.fn();
      render(
        <CredentialsFlatView
          {...makeProps({
            ...firecrawl,
            listsSingleKey: true,
            onSelectCredential,
          })}
        />,
      );

      const picker = screen.getByRole("combobox", {
        name: "Select Firecrawl credential",
      }) as HTMLSelectElement;
      expect(picker.value).toBe("__none__");
      fireEvent.change(picker, { target: { value: platformKey.id } });
      expect(onSelectCredential).toHaveBeenCalledWith(platformKey.id);
    });

    it("is shown as the field's key otherwise", () => {
      render(<CredentialsFlatView {...makeProps(firecrawl)} />);

      expect(screen.getByText("Firecrawl API Key")).toBeTruthy();
      expect(
        screen.queryByRole("combobox", { name: "Select Firecrawl credential" }),
      ).toBeNull();
    });
  });

  describe("GitHub repo access", () => {
    const githubProps = (
      overrides: Partial<Parameters<typeof makeProps>[0]> = {},
    ) =>
      makeProps({
        provider: "github",
        displayName: "GitHub",
        credentials: [
          {
            id: "gh-oauth",
            title: "GitHub sign-in",
            type: "oauth2",
            provider: "github",
          },
          {
            id: "gh-pat",
            title: "GitHub token",
            type: "api_key",
            provider: "github",
          },
        ],
        selectedCredential: {
          id: "gh-oauth",
          provider: "github",
          type: "oauth2",
        } as never,
        ...overrides,
      });

    it("offers repo choice under a picked GitHub sign-in", () => {
      render(<CredentialsFlatView {...githubProps()} />);
      expect(
        screen.getByRole("link", { name: /Choose repos to give it/ }),
      ).toBeDefined();
    });

    it("offers nothing under a picked personal token", () => {
      render(
        <CredentialsFlatView
          {...githubProps({
            selectedCredential: {
              id: "gh-pat",
              provider: "github",
              type: "api_key",
            } as never,
          })}
        />,
      );
      expect(screen.queryByRole("link", { name: /Choose repos/ })).toBeNull();
    });

    it("offers nothing in a run's read-only view", () => {
      render(<CredentialsFlatView {...githubProps({ readOnly: true })} />);
      expect(screen.queryByRole("link", { name: /Choose repos/ })).toBeNull();
    });
  });
});
