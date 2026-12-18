import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import useCredentials from "@/hooks/useCredentials";
import type { BlockIOCredentialsSubSchema } from "@/lib/autogpt-server-api/types";

import { APIKeyCredentialsModal } from "../components/APIKeyCredentialsModal/APIKeyCredentialsModal";
import { CredentialTypeSelector } from "../components/CredentialTypeSelector/CredentialTypeSelector";

// #18290: GitHub has no API keys. The prompt asks for a personal access token.

vi.mock("@/hooks/useCredentials", () => ({ default: vi.fn() }));
vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast: vi.fn(),
  useToast: () => ({ toast: vi.fn(), dismiss: vi.fn(), toasts: [] }),
}));

const mockUseCredentials = useCredentials as unknown as ReturnType<
  typeof vi.fn
>;

function schemaFor(provider: string) {
  return {
    type: "object",
    properties: {},
    credentials_provider: [provider],
    credentials_types: ["api_key"],
  } as unknown as BlockIOCredentialsSubSchema;
}

function useProvider(provider: string, providerName: string) {
  mockUseCredentials.mockReturnValue({
    isLoading: false,
    provider,
    providerName,
    supportsApiKey: true,
    supportsUserPassword: false,
    supportsHostScoped: false,
    discriminatorValue: undefined,
    savedCredentials: [],
    createAPIKeyCredentials: vi.fn(),
  });
}

beforeEach(() => useProvider("github", "GitHub"));
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("GitHub credential modal", () => {
  it("asks for a personal access token, not an API key", () => {
    render(
      <APIKeyCredentialsModal
        schema={schemaFor("github")}
        open
        onClose={vi.fn()}
        onCredentialsCreate={vi.fn()}
      />,
    );

    expect(
      screen.getByText("Add new personal access token for GitHub"),
    ).toBeDefined();
    expect(screen.getByLabelText("Personal Access Token")).toBeDefined();
    expect(
      screen.getByPlaceholderText("Enter Personal Access Token..."),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Add Personal Access Token" }),
    ).toBeDefined();
    expect(screen.queryByText(/API key/i)).toBeNull();
    expect(
      screen
        .getByRole("link", { name: "account settings" })
        .getAttribute("href"),
    ).toBe("https://github.com/settings/tokens");
  });

  it("keeps API key wording and no link for other providers", () => {
    useProvider("openai", "OpenAI");
    render(
      <APIKeyCredentialsModal
        schema={schemaFor("openai")}
        open
        onClose={vi.fn()}
        onCredentialsCreate={vi.fn()}
      />,
    );

    expect(screen.getByText("Add new API key for OpenAI")).toBeDefined();
    expect(screen.getByRole("button", { name: "Add API Key" })).toBeDefined();
    expect(screen.queryByRole("link")).toBeNull();
  });
});

describe("GitHub credential type selector", () => {
  it("names the tab and the form after a personal access token", () => {
    render(
      <CredentialTypeSelector
        schema={schemaFor("github")}
        open
        onClose={vi.fn()}
        provider="github"
        providerName="GitHub"
        supportedTypes={["api_key"]}
        onCredentialsCreate={vi.fn()}
        onOAuthLogin={vi.fn()}
        onOpenPasswordModal={vi.fn()}
        onOpenHostScopedModal={vi.fn()}
      />,
    );

    expect(
      screen.getByRole("tab", { name: "Personal Access Token" }),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Add Personal Access Token" }),
    ).toBeDefined();
    expect(screen.queryByText(/API key/i)).toBeNull();
  });
});
