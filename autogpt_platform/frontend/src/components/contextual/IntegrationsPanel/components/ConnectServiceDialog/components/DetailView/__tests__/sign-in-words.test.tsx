import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { Toaster } from "@/components/molecules/Toast/toaster";
import { OAuthCallbackError } from "@/lib/oauth-callback";
import {
  OAUTH_ERROR_FLOW_CANCELED,
  OAUTH_ERROR_FLOW_TIMED_OUT,
} from "@/lib/oauth-popup";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";

import { McpConnectPanel } from "../McpConnectPanel";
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

const fails = (error: Error) => () => Promise.reject(error);
const TIMED_OUT = fails(new Error(OAUTH_ERROR_FLOW_TIMED_OUT));
const WINDOW = { login_url: "https://service.test", state_token: "a-state" };

beforeEach(() => {
  popup.outcomes = [];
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
    expect(document.querySelector("[data-sonner-toast]")).toBeNull();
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
    expect(document.querySelector("[data-sonner-toast]")).toBeNull();
  });
});
