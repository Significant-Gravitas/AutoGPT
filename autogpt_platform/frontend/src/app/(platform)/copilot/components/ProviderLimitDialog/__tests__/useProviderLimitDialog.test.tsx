import {
  getGetV2GetSessionQueryKey,
  getGetV2ListChatConnectionsQueryKey,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { getGetV2ListChatConnectionsMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import type { AIConnectionOffer } from "@/app/api/__generated__/models/aIConnectionOffer";
import { server } from "@/mocks/mock-server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { describe, expect, it } from "vitest";

import { useProviderLimitDialog } from "../useProviderLimitDialog";

const grok = {
  offer_id: "xai:cred-x",
  auth_provider: "xai",
  display_name: "Grok",
  auth_method: "api_key",
  credential_id: "cred-x",
  selectable: true,
  tiers: [],
  limitations: [],
} as unknown as AIConnectionOffer;

function alternativeFor(target: "cloud" | "local") {
  server.use(getGetV2ListChatConnectionsMockHandler200({ offers: [grok] }));
  const client = new QueryClient();
  client.setQueryData(getGetV2GetSessionQueryKey("chat-1"), {
    status: 200,
    data: { metadata: { execution_target: { kind: target } } },
  });

  function wrapper({ children }: { children: ReactNode }) {
    return (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    );
  }

  const hook = renderHook(
    () =>
      useProviderLimitDialog({
        failure: {
          kind: "usage_limit",
          message: "Limit reached",
          authProvider: "platform",
          credentialId: null,
          resetsAt: null,
          retryable: false,
          reconnectFixesIt: false,
        },
        sessionId: "chat-1",
        onDismiss: () => {},
      }),
    { wrapper },
  );

  async function loaded() {
    await waitFor(() =>
      expect(
        client
          .getQueriesData({ queryKey: getGetV2ListChatConnectionsQueryKey() })
          .some(([, data]) => data !== undefined),
      ).toBe(true),
    );
  }

  return { ...hook, loaded };
}

describe("useProviderLimitDialog with an xAI key", () => {
  it("offers Grok to a Cloud chat", async () => {
    const { result } = alternativeFor("cloud");

    await waitFor(() =>
      expect(result.current.alternative?.auth_provider).toBe("xai"),
    );
  });

  it("does not offer Grok to a chat running on the user's computer", async () => {
    const { result, loaded } = alternativeFor("local");

    await loaded();

    expect(result.current.alternative).toBeNull();
  });
});
