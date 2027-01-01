import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { Toaster } from "@/components/molecules/Toast/toaster";
import { toast } from "@/components/molecules/Toast/use-toast";
import { OAuthCallbackError } from "@/lib/oauth-callback";
import {
  OAUTH_ERROR_FLOW_CANCELED,
  OAUTH_ERROR_FLOW_TIMED_OUT,
} from "@/lib/oauth-popup";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";

import { McpConnectPanel } from "../McpConnectPanel";
import { OAuthConnectButton } from "../OAuthConnectButton";
import { useOAuthConnect } from "../useOAuthConnect";

const popup = vi.hoisted(() => ({
  // What becomes of each sign-in, in turn.
  outcomes: [] as (() => Promise<{ code: string; state: string }>)[],
}));

vi.mock("@/lib/oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: () => null,
  openOAuthPopup: () => ({
    promise: popup.outcomes.shift()!(),
    cleanup: { abort: vi.fn() },
    popupBlocked: false,
    fallbackBlocked: false,
  }),
}));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return { ...actual, toast: vi.fn(actual.toast) };
});

const fails = (error: Error) => () => Promise.reject(error);
const TIMED_OUT = fails(new Error(OAUTH_ERROR_FLOW_TIMED_OUT));
const WINDOW = { login_url: "https://service.test", state_token: "a-state" };

beforeEach(() => {
  popup.outcomes = [];
  vi.mocked(toast).mockClear();
  server.use(
    http.get("*/api/integrations/:provider/login", () =>
      HttpResponse.json(WINDOW),
    ),
    http.post("*/api/mcp/oauth/login", () => HttpResponse.json(WINDOW)),
  );
});

function SignIn() {
  const { connect, isPending } = useOAuthConnect({
    provider: "google",
    onSuccess: vi.fn(),
  });
  return (
    <button onClick={() => void connect()} disabled={isPending}>
      Connect
    </button>
  );
}

async function press() {
  const button = await screen.findByRole("button", { name: "Connect" });
  await waitFor(() => expect(button).toHaveProperty("disabled", false));
  await userEvent.click(button);
}

describe("A sign-in from the connect dialog that came to nothing", () => {
  it("takes the last one's message away with the next try", async () => {
    popup.outcomes = [TIMED_OUT, () => new Promise(() => {})];
    render(
      <>
        <SignIn />
        <Toaster />
      </>,
    );
    await press();
    const title = "The Google sign-in wasn't finished in time";
    expect(await screen.findByText(title)).toBeDefined();
    await press();
    await waitFor(() => expect(screen.queryByText(title)).toBeNull());
  });

  it("says nothing to somebody who ended it on our own page", async () => {
    popup.outcomes = [fails(new Error(OAUTH_ERROR_FLOW_CANCELED))];
    render(
      <>
        <SignIn />
        <Toaster />
      </>,
    );
    await press();
    await waitFor(() => expect(popup.outcomes).toHaveLength(0));
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Connect" })).toHaveProperty(
        "disabled",
        false,
      ),
    );
    expect(toast).not.toHaveBeenCalled();
  });

  it("says what went wrong beside the button, and takes it away with the next try", async () => {
    popup.outcomes = [
      fails(new OAuthCallbackError("refused", null)),
      () => Promise.resolve({ code: "a-code", state: "a-state" }),
      () => new Promise(() => {}),
    ];
    server.use(
      http.post("*/api/integrations/:provider/callback", () =>
        HttpResponse.error(),
      ),
    );
    render(
      <>
        <OAuthConnectButton
          provider="google"
          providerName="Google"
          buttonLabel="Connect"
          onSuccess={vi.fn()}
        />
        <Toaster />
      </>,
    );
    await press();
    expect((await screen.findByRole("alert")).textContent).toBe(
      "Google refused the sign-in. Nothing changed. Try again, or sign in with another account.",
    );
    await press();
    await waitFor(() =>
      expect(screen.getByRole("alert").textContent).toBe(
        "We don't know whether Google is connected now. The answer got lost. Look for it in your connections before you try again.",
      ),
    );
    await press();
    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
    expect(toast).not.toHaveBeenCalled();
  });

  const openPanel = (serviceName?: string) =>
    render(
      <>
        <McpConnectPanel
          onSuccess={vi.fn()}
          serviceName={serviceName}
          initialServerURL="https://mcp.linear.test/sse"
          allowedAuthMethods={["oauth"]}
        />
        <Toaster />
      </>,
    );

  it.each([
    ["the service from our catalog", "Linear", "Linear"],
    ["a server by its address", undefined, "mcp.linear.test"],
  ])("names %s", async (_, serviceName, name) => {
    popup.outcomes = [TIMED_OUT];
    openPanel(serviceName);
    await press();
    expect(
      await screen.findByText(`The ${name} sign-in wasn't finished in time`),
    ).toBeDefined();
    expect(screen.queryByText(/OAuth/)).toBeNull();
  });

  it("says what went wrong in the panel itself", async () => {
    popup.outcomes = [fails(new OAuthCallbackError("refused", null))];
    openPanel("Linear");
    await press();
    expect(
      await screen.findByText(
        "Linear refused the sign-in. Nothing changed. Try again, or sign in with another account.",
      ),
    ).toBeDefined();
    expect(toast).not.toHaveBeenCalled();
  });

  const SIGNED_IN = () => Promise.resolve({ code: "a-code", state: "a-state" });
  const UNKNOWN = "We don't know whether Google is connected now";

  it.each([
    ["the network dropped", () => HttpResponse.error(), UNKNOWN],
    [
      "nothing behind the gateway answered",
      () => HttpResponse.json({ detail: "Gateway" }, { status: 504 }),
      UNKNOWN,
    ],
    [
      "our server refused it",
      () => HttpResponse.json({ detail: "Not this one." }, { status: 400 }),
      "The Google sign-in didn't work",
    ],
  ])(
    "says what it knows once it was handed over: %s",
    async (_, answer, title) => {
      popup.outcomes = [SIGNED_IN];
      server.use(http.post("*/api/integrations/:provider/callback", answer));
      render(
        <>
          <SignIn />
          <Toaster />
        </>,
      );
      await press();
      expect(await screen.findByText(title)).toBeDefined();
      if (title === UNKNOWN)
        expect(screen.queryByText(/Nothing changed/)).toBeNull();
    },
  );

  it("says so in the panel of an MCP server", async () => {
    popup.outcomes = [SIGNED_IN];
    server.use(
      http.post("*/api/mcp/oauth/callback", () => HttpResponse.error()),
    );
    openPanel("Linear");
    await press();
    expect(
      await screen.findByText(
        "We don't know whether Linear is connected now. The answer got lost. Look for it in your connections before you try again.",
      ),
    ).toBeDefined();
  });

  it("takes a message that stays away once somebody connects in another way", async () => {
    popup.outcomes = [TIMED_OUT];
    server.use(
      http.post("*/api/mcp/discover-tools", () =>
        HttpResponse.json({ tools: [], server_name: "Linear" }),
      ),
      http.post("*/api/mcp/token", () => new Promise(() => {})),
    );
    render(
      <>
        <McpConnectPanel
          onSuccess={vi.fn()}
          serviceName="Linear"
          initialServerURL="https://mcp.linear.test/sse"
        />
        <Toaster />
      </>,
    );
    await press();
    const title = "The Linear sign-in wasn't finished in time";
    expect(await screen.findByText(title)).toBeDefined();
    await userEvent.click(
      screen.getByRole("button", { name: "Use an API token instead" }),
    );
    await userEvent.type(
      screen.getByPlaceholderText(/paste api token/i),
      "a-token",
    );
    await userEvent.click(screen.getByRole("button", { name: "Save token" }));
    await waitFor(() => expect(screen.queryByText(title)).toBeNull());
  });
});
