import { expect, it } from "vitest";

import type { CredentialsProvidersContextType } from "@/providers/agent-credentials/credentials-provider";

import { getDeletedKeys } from "./deleted-keys";

it.each([
  ["isn't taken for deleted where the team's couldn't be read", true, 0],
  ["is where they could", false, 1],
])("a key that isn't listed %s", (_, hasUnreadShared, deleted) => {
  const providers = {
    stripe: { provider: "stripe", savedCredentials: [], hasUnreadShared },
  } as unknown as CredentialsProvidersContextType;
  const key = { id: "stripe-1", provider: "stripe", type: "api_key" } as const;
  expect(getDeletedKeys({ stripe: key }, providers)).toHaveLength(deleted);
});
