import { getGetPlatformConfigMockHandler200 } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { DeviceAuthConnectButton } from "../DeviceAuthConnectButton";

const INITIATE_URL =
  "http://localhost:3000/api/proxy/api/internal/integrations/:provider/device-auth/initiate";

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
  it("keeps the generic title for a service that is not a subscription", async () => {
    await clickConnect("stripe_link", "Stripe Link");

    expect(
      await screen.findByText("Connecting a service needs an active plan"),
    ).toBeDefined();
    expect(screen.queryByText(/Microsoft needs/)).toBeNull();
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
