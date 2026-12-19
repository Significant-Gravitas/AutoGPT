import type { ExistingCredentialsOffer } from "@/components/contextual/CredentialsInput/components/ConnectCredentialDialog/helpers";
import { CredentialsProvidersContext } from "@/providers/agent-credentials/credentials-provider";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { useState, type ReactNode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ConnectorRow } from "../ConnectorRow";
import {
  toConnectorRows,
  type ConnectorRequest,
  type ConnectorRow as Row,
} from "../helpers";

vi.mock("@/app/api/__generated__/endpoints/experts/experts", () => ({
  useListExpertCredentials: () => ({
    data: undefined,
    isPending: false,
    isError: false,
    isFetching: false,
    refetch: vi.fn(),
  }),
  useGrantExpertCredentials: () => ({ mutateAsync: vi.fn(), isPending: false }),
  getListExpertCredentialsQueryKey: (expertId?: string) => [
    `/api/internal/experts/${expertId}/credentials`,
  ],
}));

vi.mock(
  "@/components/contextual/CredentialsInput/components/ConnectCredentialDialog/ConnectCredentialDialog",
  () => ({
    ConnectCredentialDialog: ({
      open,
      existing,
    }: {
      open: boolean;
      existing?: ExistingCredentialsOffer;
    }) =>
      open ? (
        <div data-testid="connect-dialog">
          {existing?.purpose && <span>{`purpose-${existing.purpose}`}</span>}
          {existing?.credentials.map((credential) => (
            <button
              key={credential.id}
              onClick={() => void existing.onUse(credential)}
            >
              {`use-${credential.title}`}
            </button>
          ))}
        </div>
      ) : null,
  }),
);

const work = {
  id: "cred-work",
  provider: "github",
  type: "api_key",
  title: "work",
};
const personal = { ...work, id: "cred-personal", title: "personal" };

function providers(saved: (typeof work)[]) {
  return {
    github: {
      provider: "github",
      providerName: "github",
      savedCredentials: saved,
      oAuthCallback: vi.fn(),
      createAPIKeyCredentials: vi.fn(),
      createUserPasswordCredentials: vi.fn(),
      createHostScopedCredentials: vi.fn(),
      deleteCredentials: vi.fn(),
    },
  } as unknown as React.ContextType<typeof CredentialsProvidersContext>;
}

function row(overrides: Partial<Row> = {}): Row {
  return {
    provider: "github",
    displayName: "GitHub",
    description: "Issues, pull requests, repositories",
    schema: {
      credentials_provider: ["github"],
      credentials_types: ["api_key"],
    },
    selected: undefined,
    hasUnansweredTarget: false,
    rejectedCredentialIds: [],
    select: vi.fn(),
    onConnected: vi.fn(),
    ...overrides,
  };
}

function StatefulRow({ current }: { current: Row }) {
  const [selected, setSelected] = useState(current.selected);
  return (
    <ConnectorRow
      row={{
        ...current,
        selected,
        select: (value) => {
          current.select(value);
          setSelected(value);
        },
      }}
    />
  );
}

function renderRow(current: Row, saved: (typeof work)[]) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  function Wrapper({ children }: { children: ReactNode }) {
    return (
      <QueryClientProvider client={client}>
        <CredentialsProvidersContext.Provider value={providers(saved)}>
          {children}
        </CredentialsProvidersContext.Provider>
      </QueryClientProvider>
    );
  }
  return render(<StatefulRow current={current} />, { wrapper: Wrapper });
}

afterEach(cleanup);

describe("ConnectorRow with several saved accounts for one provider", () => {
  it("offers the accounts instead of picking one or asking for a new sign-in", () => {
    const current = row();
    renderRow(current, [work, personal]);

    expect(current.select).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("Choose account"));

    expect(screen.getByText("use-work")).toBeDefined();
    expect(screen.getByText("use-personal")).toBeDefined();
  });

  it("selects the account the user chose and keeps it", () => {
    const current = row();
    renderRow(current, [work, personal]);

    fireEvent.click(screen.getByText("Choose account"));
    fireEvent.click(screen.getByText("use-personal"));

    expect(current.select).toHaveBeenLastCalledWith(
      expect.objectContaining({ id: "cred-personal", provider: "github" }),
    );
    expect(current.onConnected).toHaveBeenCalled();
    // Two accounts still match, which used to clear the selection again.
    expect(screen.getByText("Connected")).toBeDefined();
  });

  it("fills a matching card that arrives after the first auto-selection", async () => {
    const first: ConnectorRequest = {
      id: "first",
      fields: [["account", row().schema]],
      selected: {},
      onChange: vi.fn(),
      onConnected: vi.fn(),
    };
    const second = { ...first, id: "second", onChange: vi.fn() };
    const [initial] = toConnectorRows([first], []);
    const view = renderRow(initial, [work]);
    await waitFor(() =>
      expect(first.onChange).toHaveBeenCalledWith(
        "account",
        expect.objectContaining({ id: work.id }),
      ),
    );

    const selected = { ...work, type: "api_key" as const };
    const [merged] = toConnectorRows(
      [{ ...first, selected: { account: selected } }, second],
      [],
    );
    view.rerender(<StatefulRow current={merged} />);

    await waitFor(() => {
      expect(second.onChange).toHaveBeenCalledWith("account", selected);
      expect(first.onChange).toHaveBeenCalledTimes(1);
      expect(first.onConnected).not.toHaveBeenCalled();
    });
  });

  it("keeps a late card empty when it reports another saved account was refused", async () => {
    const first: ConnectorRequest = {
      id: "first",
      fields: [["account", row().schema]],
      selected: { account: { ...work, type: "api_key" } },
      onChange: vi.fn(),
      onConnected: vi.fn(),
    };
    const late: ConnectorRequest = {
      ...first,
      id: "late",
      selected: {},
      rejectedCredentialId: personal.id,
      onChange: vi.fn(),
    };
    const [initial] = toConnectorRows([first], []);
    const view = renderRow(initial, [work, personal]);
    const [merged] = toConnectorRows([first, late], []);
    view.rerender(<StatefulRow current={merged} />);

    expect(
      await screen.findByRole("button", { name: "Reconnect" }),
    ).toBeDefined();
    expect(late.onChange).not.toHaveBeenCalled();
    expect(first.onChange).not.toHaveBeenCalled();
    expect(first.onConnected).not.toHaveBeenCalled();
  });

  it("does not fill an empty third card when the first two accounts differ", async () => {
    const cards = [work, personal].map(
      (account): ConnectorRequest => ({
        id: account.id,
        fields: [["account", row().schema]],
        selected: { account: { ...account, type: "api_key" } },
        onChange: vi.fn(),
        onConnected: vi.fn(),
      }),
    );
    cards.push({ ...cards[0], id: "empty", selected: {}, onChange: vi.fn() });
    const [merged] = toConnectorRows(cards, []);
    expect(merged.fillMissing).toBeUndefined();
    renderRow(merged, [work, personal]);

    expect(
      await screen.findByRole("button", { name: "Connect" }),
    ).toBeDefined();
    expect(merged.hasUnansweredTarget).toBe(true);
    for (const card of cards) expect(card.onChange).not.toHaveBeenCalled();
  });

  it.each([true, false])(
    "clears only the account missing a new scope (narrow account first: %s)",
    async (narrowFirst) => {
      const narrow = { ...work, type: "oauth2" as const, scopes: ["repo"] };
      const wide = {
        ...personal,
        type: "oauth2" as const,
        scopes: ["repo", "workflow"],
      };
      function card(
        id: string,
        scopes: string[],
        selected?: typeof narrow,
      ): ConnectorRequest {
        return {
          id,
          fields: [
            [
              "account",
              {
                credentials_provider: ["github"],
                credentials_types: ["oauth2"],
                credentials_scopes: scopes,
              },
            ],
          ],
          selected: selected ? { account: selected } : {},
          onChange: vi.fn(),
          onConnected: vi.fn(),
        };
      }
      const a = card("a", ["repo"], narrow);
      const b = card("b", ["repo"], wide);
      const late = card("late", ["workflow"]);
      const cards = narrowFirst ? [a, b] : [b, a];
      const [initial] = toConnectorRows(cards, []);
      const view = renderRow(initial, [narrow, wide]);
      const [merged] = toConnectorRows([...cards, late], []);
      view.rerender(<StatefulRow current={merged} />);
      await waitFor(() =>
        expect(a.onChange).toHaveBeenCalledWith("account", undefined),
      );
      expect(b.onChange).not.toHaveBeenCalled();
      expect(late.onChange).not.toHaveBeenCalled();
    },
  );

  it("still connects a single saved account on its own", () => {
    const current = row();
    renderRow(current, [work]);

    expect(current.select).toHaveBeenCalledWith(
      expect.objectContaining({ id: "cred-work" }),
    );
    expect(screen.queryByText("Choose account")).toBeNull();
  });
});

describe("ConnectorRow with several untitled sign-ins for one provider", () => {
  it("names each account by its email so they can be told apart", () => {
    // Google and most OAuth sign-ins store no title, only the account's email.
    const signIn = (id: string, username: string) => ({
      id,
      provider: "github",
      type: "oauth2",
      title: undefined,
      username,
      scopes: [],
    });
    renderRow(
      row({
        schema: {
          credentials_provider: ["github"],
          credentials_types: ["oauth2"],
        },
      }),
      [
        signIn("cred-work", "work@example.com"),
        signIn("cred-personal", "me@example.com"),
      ] as never,
    );

    fireEvent.click(screen.getByText("Choose account"));

    expect(screen.getByText("use-work@example.com")).toBeDefined();
    expect(screen.getByText("use-me@example.com")).toBeDefined();
    expect(screen.queryByText("use-GitHub")).toBeNull();
  });

  it("auto-selects a single untitled account by its email", () => {
    const signIn = {
      id: "cred-google",
      provider: "github",
      type: "oauth2",
      title: undefined,
      username: "otto@example.com",
      scopes: [],
    };
    const current = row({
      schema: {
        credentials_provider: ["github"],
        credentials_types: ["oauth2"],
      },
    });
    renderRow(current, [signIn] as never);

    expect(current.select).toHaveBeenCalledWith({
      id: "cred-google",
      provider: "github",
      type: "oauth2",
      title: "otto@example.com",
    });
  });
});

describe("ConnectorRow with a refused credential", () => {
  it("says Connect when the refused credential is not among this provider's", () => {
    // One card's rejection reaches every row it asks for, and the refused
    // account may since have been deleted: neither is this row's to renew.
    renderRow(row({ rejectedCredentialIds: ["cred-twitter"] }), []);

    expect(screen.getByRole("button", { name: "Connect" })).toBeDefined();
  });

  it("offers the other accounts and selects nothing on its own", () => {
    const current = row({ rejectedCredentialIds: ["cred-work"] });
    renderRow(current, [work, personal]);

    expect(current.select).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Reconnect" }));

    expect(screen.getByText("purpose-choose")).toBeDefined();
    expect(screen.getByText("use-personal")).toBeDefined();
    expect(screen.queryByText("use-work")).toBeNull();
  });
});

describe("ConnectorRow when no saved account has the access a card needs", () => {
  const oauthRow = () =>
    row({
      schema: {
        credentials_provider: ["github"],
        credentials_types: ["oauth2"],
        credentials_scopes: ["repo", "read:org"],
      },
    });
  const oauth = (id: string, title: string) => ({
    id,
    provider: "github",
    type: "oauth2",
    title,
    scopes: ["repo"],
  });

  it("asks which account to update when there are several", () => {
    renderRow(oauthRow(), [
      oauth("cred-a", "work"),
      oauth("cred-b", "personal"),
    ] as never);

    fireEvent.click(screen.getByText("Connect"));

    expect(screen.getByText("purpose-update")).toBeDefined();
    expect(screen.getByText("use-work")).toBeDefined();
    expect(screen.getByText("use-personal")).toBeDefined();
  });

  it("does not ask with a single account, which is upgraded in place already", () => {
    renderRow(oauthRow(), [oauth("cred-a", "work")] as never);

    fireEvent.click(screen.getByText("Connect"));

    expect(screen.queryByText("purpose-update")).toBeNull();
  });

  it("does not ask when the card takes an API key, which no sign-in widens", () => {
    // Several OAuth accounts exist, but this row only accepts an API key:
    // naming one of them changes nothing about the key form that follows.
    renderRow(row(), [
      oauth("cred-a", "work"),
      oauth("cred-b", "personal"),
    ] as never);

    fireEvent.click(screen.getByText("Connect"));

    expect(screen.queryByText("purpose-update")).toBeNull();
    expect(screen.queryByText("use-work")).toBeNull();
  });
});
