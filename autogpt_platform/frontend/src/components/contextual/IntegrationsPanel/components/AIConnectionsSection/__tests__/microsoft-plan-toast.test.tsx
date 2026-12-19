import { getGetV2ListChatConnectionsMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getGetPlatformConfigMockHandler200 } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { render, screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AIConnectionsSection } from "../AIConnectionsSection";

vi.mock("@/lib/oauth-popup", async (original) => ({
  ...(await original<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: vi.fn(() => null),
}));

const NAMED_TITLE = "Connecting Microsoft needs an active plan";
const GENERIC_TITLE = "Connecting a service needs an active plan";

let loginRequests: string[] = [];
let codeRequests: string[] = [];

beforeEach(() => {
  loginRequests = [];
  codeRequests = [];
  server.use(
    getGetPlatformConfigMockHandler200({ payment_enabled: true }),
    getGetV2ListChatConnectionsMockHandler200({ offers: [] }),
    http.get("*/api/internal/integrations/:provider/credentials", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/internal/integrations/:provider/login", ({ params }) => {
      loginRequests.push(String(params.provider));
      return refusal();
    }),
    http.post(
      "*/api/internal/integrations/:provider/device-auth/initiate",
      ({ params }) => {
        codeRequests.push(String(params.provider));
        return refusal();
      },
    ),
  );
});

describe("connecting Microsoft 365 Copilot without a plan", () => {
  it("names Microsoft when the browser sign-in is refused", async () => {
    mockBrowserSignIn(true);
    const dialog = await openCopilotDialog();

    await userEvent.click(
      await within(dialog).findByRole("button", {
        name: "Sign in with Microsoft",
      }),
    );

    await expectNamedToast();
    expect(loginRequests).toEqual(["microsoft"]);
  });

  it("names Microsoft when the sign-in code is refused", async () => {
    mockBrowserSignIn(false);
    const dialog = await openCopilotDialog();

    await userEvent.click(
      await within(dialog).findByRole("button", { name: "Connect Microsoft" }),
    );

    await expectNamedToast();
    expect(codeRequests).toEqual(["microsoft"]);
  });
});

function refusal() {
  return HttpResponse.json(
    { detail: "A subscription is required." },
    { status: 402 },
  );
}

function mockBrowserSignIn(available: boolean) {
  server.use(
    http.get("*/api/internal/integrations/providers", () =>
      HttpResponse.json([
        {
          name: "microsoft",
          supported_auth_types: available
            ? ["oauth2", "device_oauth"]
            : ["device_oauth"],
        },
      ]),
    ),
  );
}

async function openCopilotDialog() {
  render(
    <>
      <AIConnectionsSection />
      <Toaster />
    </>,
  );
  await userEvent.click(
    await screen.findByRole("button", { name: "Microsoft 365 Copilot" }),
  );
  return screen.findByRole("dialog");
}

async function expectNamedToast() {
  const toast = (await screen.findByText(NAMED_TITLE)).closest(
    "[data-sonner-toast]",
  );
  expect(toast).not.toBeNull();
  const inToast = within(toast as HTMLElement);
  expect(await inToast.findByText("Choose one to continue.")).toBeDefined();
  const plans = await inToast.findByRole("link", { name: "See plans" });
  expect(plans.getAttribute("href")).toBe("/settings/billing");
  expect(screen.queryByText(GENERIC_TITLE)).toBeNull();
}
