import { getGetV1ListCredentialsMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatInput } from "../ChatInput";

vi.mock("@/services/feature-flags/use-get-flag", async (importActual) => ({
  ...(await importActual<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: () => false,
}));

afterEach(() => {
  vi.clearAllMocks();
});

// Assembled at run time so no secret scanner mistakes them for leaked keys.
// An AWS key ID needs its secret too, so it gets the warning alone.
const AWS_KEY_ID = "AK" + "IAZ2Q4W6E8R0T2Y4U6";
const GITHUB_TOKEN = "ghp" + "_" + "aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bC1eF3hJ5";
const WARNING = /this looks like an api key or other secret/i;

function composer() {
  return screen.getByRole("textbox") as HTMLTextAreaElement;
}

describe("ChatInput secret warning", () => {
  it("warns about a pasted AWS key ID and keeps the text as pasted", async () => {
    const user = userEvent.setup();
    render(<ChatInput onSend={vi.fn()} />);

    await user.click(composer());
    await user.paste(`use this token ${AWS_KEY_ID}`);

    const warning = await screen.findByText(WARNING);
    const link = screen.getByRole("link", { name: "Integrations" });
    expect(link.getAttribute("href")).toBe("/settings/integrations");
    expect(link.getAttribute("target")).toBe("_blank");
    expect(warning.textContent).toContain("Otto");
    expect(composer().value).toBe(`use this token ${AWS_KEY_ID}`);
    expect(
      screen.queryByRole("button", { name: "Save as a connection" }),
    ).toBeNull();
  });

  it("puts the warning into a status region that was already there, so it is announced", async () => {
    const user = userEvent.setup();
    render(<ChatInput onSend={vi.fn()} />);

    const region = screen.getByTestId("secret-paste-notice");
    expect(region.getAttribute("role")).toBe("status");
    expect(region.textContent).toBe("");

    await user.click(composer());
    await user.paste(AWS_KEY_ID);

    const warning = await screen.findByText(WARNING);
    expect(screen.getByTestId("secret-paste-notice")).toBe(region);
    expect(region.contains(warning)).toBe(true);
  });

  it("names the expert the chat is with instead of Otto", async () => {
    const user = userEvent.setup();
    render(<ChatInput onSend={vi.fn()} assistantName="Maria" />);

    await user.click(composer());
    await user.paste(AWS_KEY_ID);

    const warning = await screen.findByText(WARNING);
    expect(warning.textContent).toContain("To let Maria use a key");
    expect(warning.textContent).not.toContain("Otto");
  });

  it("drops the warning once the key is removed", async () => {
    const user = userEvent.setup();
    render(<ChatInput onSend={vi.fn()} />);

    await user.click(composer());
    await user.paste(AWS_KEY_ID);
    await screen.findByText(WARNING);

    await user.clear(composer());
    await user.type(composer(), "never mind");

    await waitFor(() => expect(screen.queryByText(WARNING)).toBeNull());
  });

  it("stays quiet for ordinary text", async () => {
    const user = userEvent.setup();
    render(<ChatInput onSend={vi.fn()} />);

    await user.type(
      composer(),
      "check commit 3f786850e387550fdab836ed7e6dc881de23001b",
    );

    expect(composer().value).toContain("3f786850");
    expect(screen.queryByText(WARNING)).toBeNull();
  });

  it("still sends a message that holds a key", async () => {
    const user = userEvent.setup();
    const onSend = vi.fn().mockResolvedValue(undefined);
    render(<ChatInput onSend={onSend} />);

    await user.click(composer());
    await user.paste(`token ${AWS_KEY_ID}`);
    await screen.findByText(WARNING);
    await user.keyboard("{Enter}");

    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1));
    expect(onSend.mock.calls[0][0]).toBe(`token ${AWS_KEY_ID}`);
    await waitFor(() => expect(screen.queryByText(WARNING)).toBeNull());
  });

  it("offers to save a GitHub token, naming the service", async () => {
    const user = userEvent.setup();
    render(<ChatInput onSend={vi.fn()} />);

    await user.click(composer());
    await user.paste(GITHUB_TOKEN);

    const warning = await screen.findByText(/this looks like a github token/i);
    expect(warning.textContent).toContain("To let Otto use it");
    expect(
      screen.getByRole("button", { name: "Save as a connection" }),
    ).toBeDefined();
  });

  it("gives the expert the chat is with access to the saved connection", async () => {
    const requests = { grants: [] as unknown[] };
    server.use(
      getGetV1ListCredentialsMockHandler([]),
      http.post("*/api/internal/integrations/github/credentials", () =>
        HttpResponse.json(
          {
            id: "cred-github",
            provider: "github",
            type: "api_key",
            title: "GitHub token",
            scopes: null,
            username: null,
          },
          { status: 201 },
        ),
      ),
      http.post(
        "*/api/internal/experts/:expertId/credentials",
        async ({ request }) => {
          requests.grants.push(await request.json());
          return HttpResponse.json([]);
        },
      ),
    );
    const user = userEvent.setup();
    render(
      <ChatInput
        onSend={vi.fn()}
        assistantName="Maria"
        expertId="expert-maria"
        expertName="Maria"
      />,
    );

    await user.click(composer());
    await user.paste(`token ${GITHUB_TOKEN}`);
    expect(
      (await screen.findByText(/this looks like a github token/i)).textContent,
    ).toContain("To let Maria use it");
    await user.click(
      screen.getByRole("button", { name: "Save as a connection" }),
    );
    await user.click(
      within(await screen.findByRole("dialog")).getByRole("button", {
        name: "Save connection",
      }),
    );

    await waitFor(() =>
      expect(requests.grants).toEqual([{ credential_ids: ["cred-github"] }]),
    );
    await waitFor(() =>
      expect(screen.getByRole("textbox").textContent).toBe(
        "token GitHub token",
      ),
    );
  });

  it("saves two keys one after the other, when one starts with the other", async () => {
    const longer = `${GITHUB_TOKEN}Z`;
    const saved: string[] = [];
    server.use(
      getGetV1ListCredentialsMockHandler([]),
      http.post(
        "*/api/internal/integrations/github/credentials",
        async (info) => {
          const body = (await info.request.json()) as { api_key: string };
          saved.push(body.api_key);
          return HttpResponse.json(
            {
              id: `cred-${saved.length}`,
              provider: "github",
              type: "api_key",
              title: `Token ${saved.length}`,
              scopes: null,
              username: null,
            },
            { status: 201 },
          );
        },
      ),
    );
    const user = userEvent.setup();
    render(<ChatInput onSend={vi.fn()} />);

    async function save() {
      await user.click(
        await screen.findByRole("button", { name: "Save as a connection" }),
      );
      await user.click(
        await screen.findByRole("button", { name: "Save connection" }),
      );
    }

    await user.click(composer());
    await user.paste(`${GITHUB_TOKEN} ${longer}`);
    await save();

    await waitFor(() =>
      expect(screen.getByRole("textbox").textContent).toBe(`Token 1 ${longer}`),
    );
    await save();

    await waitFor(() =>
      expect(screen.getByRole("textbox").textContent).toBe("Token 1 Token 2"),
    );
    expect(saved).toEqual([GITHUB_TOKEN, longer]);
  });
});
