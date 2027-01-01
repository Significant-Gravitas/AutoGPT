import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { getV1InitiateOauthFlow } from "@/app/api/__generated__/endpoints/integrations/integrations";
import { OAuthConnectButton } from "../OAuthConnectButton";

vi.mock("@/lib/oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: vi.fn(() => null),
  openOAuthPopup: vi.fn(),
}));

vi.mock("@/app/api/__generated__/endpoints/integrations/integrations", () => ({
  getV1InitiateOauthFlow: vi.fn(),
  postV1ExchangeOauthCodeForTokens: vi.fn(),
  getGetV1ListCredentialsQueryKey: vi.fn(() => ["credentials"]),
}));

describe("OAuthConnectButton for a provider with one server per account", () => {
  afterEach(() => {
    vi.clearAllMocks();
  });

  it("stays pressable with a wrong address and says what to enter", async () => {
    const user = userEvent.setup();
    render(
      <OAuthConnectButton
        provider="zendesk"
        providerName="Zendesk"
        onSuccess={vi.fn()}
      />,
    );

    await user.type(
      screen.getByLabelText("Zendesk address"),
      "acme.zendesk.co",
    );
    const button = screen.getByRole("button", {
      name: "Continue with Zendesk",
    });
    expect(button).toHaveProperty("disabled", false);
    await user.click(button);

    expect(
      await screen.findByText(/Enter your Zendesk account's address/),
    ).toBeTruthy();
    expect(getV1InitiateOauthFlow).not.toHaveBeenCalled();
  });
});
