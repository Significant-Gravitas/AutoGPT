import { getGetPlatformConfigMockHandler200 } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { DeviceAuthConnectButton } from "../DeviceAuthConnectButton";

const INITIATE_URL =
  "http://localhost:3000/api/proxy/api/integrations/:provider/device-auth/initiate";

beforeEach(() => {
  server.use(
    getGetPlatformConfigMockHandler200({ payment_enabled: true }),
    http.post(INITIATE_URL, () =>
      HttpResponse.json(
        { detail: "A subscription is required." },
        { status: 402 },
      ),
    ),
  );
});

describe("device sign-in without a plan", () => {
  it("names Microsoft 365 Copilot in the plan toast", async () => {
    await clickConnect("microsoft_365_copilot", "Microsoft 365 Copilot");

    expect(
      await screen.findByText(
        "Connecting Microsoft 365 Copilot needs an active plan",
      ),
    ).toBeDefined();
    expect(await screen.findByText("Choose one to continue.")).toBeDefined();
    const plans = await screen.findByRole("link", { name: "See plans" });
    expect(plans.getAttribute("href")).toBe("/settings/billing");
    expect(
      screen.queryByText("Connecting a service needs an active plan"),
    ).toBeNull();
  });

  it("keeps the generic title for a service that is not a subscription", async () => {
    await clickConnect("stripe_link", "Stripe Link");

    expect(
      await screen.findByText("Connecting a service needs an active plan"),
    ).toBeDefined();
    expect(screen.queryByText(/Microsoft 365 Copilot needs/)).toBeNull();
  });
});

async function clickConnect(provider: string, providerName: string) {
  render(
    <>
      <DeviceAuthConnectButton
        provider={provider}
        providerName={providerName}
        onSuccess={vi.fn()}
      />
      <Toaster />
    </>,
  );
  await userEvent.click(
    await screen.findByRole("button", { name: `Connect ${providerName}` }),
  );
}
