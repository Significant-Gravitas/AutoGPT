import { getGetV2ListChatConnectionsMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { server } from "@/mocks/mock-server";
import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, it } from "vitest";

import { ProviderLimitDialog } from "../ProviderLimitDialog";

describe("ProviderLimitDialog for spent xAI credits", () => {
  it("does not tell the user to wait for credits to reset", async () => {
    server.use(getGetV2ListChatConnectionsMockHandler200({ offers: [] }));

    render(
      <ProviderLimitDialog
        failure={{
          kind: "usage_limit",
          message: "Your xAI account is out of credits.",
          authProvider: "xai",
          credentialId: "cred-x",
          resetsAt: null,
          retryable: false,
          reconnectFixesIt: false,
        }}
        sessionId="chat-1"
        onDismiss={() => {}}
      />,
    );

    expect(await screen.findByText(/add credits with xAI/)).toBeDefined();
    expect(screen.queryByText(/reset/)).toBeNull();
  });
});
