import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { useForm } from "react-hook-form";
import { describe, expect, it, vi } from "vitest";

import { useOAuthServer } from "@/components/contextual/OAuthServerField/useOAuthServer";
import type { ApiKeyConnectFormValues } from "../../DetailView/schema";
import { AuthType } from "../../../helpers";
import { WorkflowConnectionView } from "../WorkflowConnectionView";

function Zendesk({ onSignIn }: { onSignIn: () => void }) {
  const server = useOAuthServer("zendesk");
  const form = useForm<ApiKeyConnectFormValues>();
  return (
    <WorkflowConnectionView
      provider={{
        id: "zendesk",
        serviceId: "zendesk",
        name: "Zendesk",
        supportedAuthTypes: [AuthType.oauth2],
      }}
      options={{ onSignIn, isConnecting: false, server }}
      form={form}
      onApiKeySubmit={vi.fn()}
      onConnected={vi.fn()}
    />
  );
}

describe("WorkflowConnectionView for a provider with one server per account", () => {
  it("asks for the account's address before its sign-in", async () => {
    const onSignIn = vi.fn();
    const user = userEvent.setup();
    render(<Zendesk onSignIn={onSignIn} />);

    const signIn = screen.getByRole("button", {
      name: "Continue with Zendesk",
    });
    expect(signIn).toHaveProperty("disabled", true);

    await user.type(screen.getByLabelText("Zendesk address"), "acme");
    expect(signIn).toHaveProperty("disabled", false);
    await user.click(signIn);
    expect(onSignIn).toHaveBeenCalledTimes(1);
  });

  it("says what to enter for an address that is not a Zendesk account", async () => {
    const user = userEvent.setup();
    render(<Zendesk onSignIn={vi.fn()} />);

    const field = screen.getByLabelText("Zendesk address");
    await user.type(field, "support.acme.com");
    await user.tab();

    expect(
      await screen.findByText(/Enter your Zendesk account's address/),
    ).toBeTruthy();
    expect(
      screen.getByRole("button", { name: "Continue with Zendesk" }),
    ).toHaveProperty("disabled", true);
  });
});
