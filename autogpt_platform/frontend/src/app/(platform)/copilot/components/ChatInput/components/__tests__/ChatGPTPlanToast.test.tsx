import { getGetPlatformConfigMockHandler200 } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { useCopilotUIStore } from "../../../../store";
import { ConnectionPicker } from "../ConnectionPicker/ConnectionPicker";
import { mockMaxUpgrade, openPicker } from "./maxUpgradeFixtures";

const openOAuthPopup = vi.fn();
vi.mock("@/lib/oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: () => null,
  openOAuthPopup: (...args: unknown[]) => openOAuthPopup(...args),
}));

const CODEX_LOGIN_URL =
  "http://localhost:3000/api/proxy/api/integrations/codex/login";
const MAX_TITLE = "Connecting ChatGPT needs a Max plan";

beforeEach(() => {
  openOAuthPopup.mockReset();
  useCopilotUIStore.setState({
    copilotLlmAuth: null,
    copilotLlmModel: "standard",
  });
});

describe("connecting ChatGPT below Max", () => {
  it("says ChatGPT needs a Max plan and links to the upgrade", async () => {
    mockBilling(true);
    mockCodexLogin(
      HttpResponse.json(
        { detail: "A Max plan or higher is required to use ChatGPT." },
        { status: 402 },
      ),
    );
    await clickConnect();

    const toast = (await screen.findByText(MAX_TITLE)).closest(
      "[data-sonner-toast]",
    );
    expect(toast).not.toBeNull();
    expect(
      await screen.findByText(
        "Use your ChatGPT subscription on Max or higher.",
      ),
    ).toBeDefined();
    const upgrade = await waitFor(() => {
      const links = screen
        .getAllByRole("link", { name: "Upgrade to Max" })
        .filter((link) => toast?.contains(link));
      expect(links).toHaveLength(1);
      return links[0];
    });
    expect(upgrade.getAttribute("href")).toBe("/settings/billing?upgrade=MAX");
    expect(
      screen.queryByText("Connecting a service needs an active plan"),
    ).toBeNull();
    expect(screen.queryByText("Choose one to continue.")).toBeNull();
    expect(openOAuthPopup).not.toHaveBeenCalled();
  });

  it("points a server without billing at whoever runs it", async () => {
    mockBilling(false);
    mockCodexLogin(
      HttpResponse.json({ detail: "Payment required." }, { status: 402 }),
    );
    await clickConnect();

    const toast = (await screen.findByText(MAX_TITLE)).closest(
      "[data-sonner-toast]",
    );
    expect(toast).not.toBeNull();
    expect(
      await screen.findByText("Ask whoever runs this server to set one up."),
    ).toBeDefined();
    expect(
      screen.queryByText("Use your ChatGPT subscription on Max or higher."),
    ).toBeNull();
    expect(
      within(toast as HTMLElement).queryByRole("link", {
        name: "Upgrade to Max",
      }),
    ).toBeNull();
  });

  it("keeps the generic failure toast for errors that are not about the plan", async () => {
    mockBilling(true);
    mockCodexLogin(
      HttpResponse.json({ detail: "Sign-in is down." }, { status: 500 }),
    );
    await clickConnect();

    expect(
      await screen.findByText("The ChatGPT sign-in didn't work"),
    ).toBeDefined();
    expect(screen.getByText("Sign-in is down.")).toBeDefined();
    expect(screen.queryByText(MAX_TITLE)).toBeNull();
  });
});

function mockBilling(enabled: boolean) {
  server.use(getGetPlatformConfigMockHandler200({ payment_enabled: enabled }));
}

function mockCodexLogin(response: Response) {
  server.use(http.get(CODEX_LOGIN_URL, () => response.clone()));
}

async function clickConnect() {
  mockMaxUpgrade();
  render(
    <>
      <ConnectionPicker />
      <Toaster />
    </>,
  );
  await openPicker();
  await userEvent.click(
    await screen.findByRole("button", {
      name: "Connect a ChatGPT subscription",
    }),
  );
}
