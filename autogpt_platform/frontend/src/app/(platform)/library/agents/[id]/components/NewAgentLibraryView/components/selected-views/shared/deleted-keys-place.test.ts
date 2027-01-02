import { http, HttpResponse } from "msw";
import { expect, it } from "vitest";

import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { RunPlace } from "@/components/contextual/CredentialsInput/run-place/helpers";
import { server } from "@/mocks/mock-server";
import type { CredentialsProvidersContextType } from "@/providers/agent-credentials/credentials-provider";

import { findDeletedKeys } from "../SelectedScheduleView/components/EditScheduleModal/find-deleted-keys";

const KEY = { id: "stripe-1", provider: "stripe", type: "api_key" };
const OWN = { ...KEY, id: "mine-1" };

const place = (shared: unknown[] | null) =>
  ({
    readSharedAgain: () =>
      Promise.resolve(shared as SharedCredentialMeta[] | null),
  }) as RunPlace;

it.each([
  ["the team has it by now", place([{ ...KEY, owner_type: "TEAM" }]), 0, false],
  ["the team doesn't have it either", place([]), 1, false],
  ["the team's can't be read", place(null), 0, true],
  ["it runs for one person", null, 1, false],
])(
  "before a schedule's key is called deleted: %s",
  async (_, where, deleted, keysUnread) => {
    server.use(
      http.get("*/api/integrations/credentials", () =>
        HttpResponse.json([OWN]),
      ),
    );
    const found = await findDeletedKeys(
      {
        input_credentials: { stripe: KEY },
      } as unknown as GraphExecutionJobInfo,
      {
        stripe: { savedCredentials: [] },
      } as unknown as CredentialsProvidersContextType,
      where,
    );
    expect(found.deletedKeys).toHaveLength(deleted);
    expect(found.keysUnread).toBe(keysUnread);
    // Only the person's own join the page's own list.
    expect(found.unlistedKeys.map(({ id }) => id)).toEqual(
      keysUnread ? [] : [OWN.id],
    );
  },
);
