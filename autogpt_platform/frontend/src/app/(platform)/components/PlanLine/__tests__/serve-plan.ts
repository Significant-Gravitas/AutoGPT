import { getGetV2ListChatConnectionsMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getGetV2GetOrganizationPlanMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { AIConnectionOffer } from "@/app/api/__generated__/models/aIConnectionOffer";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { server } from "@/mocks/mock-server";
import { act, waitFor } from "@/tests/integrations/test-utils";
import type { QueryClient } from "@tanstack/react-query";
import { expect, vi, type Mock } from "vitest";

const DEC_20 = new Date("2026-12-21T00:00:00Z");

/** The states in which the server refuses new work, with the words a control
 *  that is off carries. */
export const STOPPED: [OrgPlanResponse["state"], string][] = [
  ["ended", "Read-only until Acme's plan is renewed"],
  ["none", "Starts when Acme has a plan"],
  ["canceled", "Starts again when Acme has a plan"],
];

/** The states in which it refuses nothing. */
export const RUNNING: OrgPlanResponse["state"][] = [
  "active",
  "grace",
  "not_required",
];

export const PLAN_LINE = /^Acme's plan ended on Dec 20\. It's read-only/;

export const PLATFORM: AIConnectionOffer = {
  offer_id: "platform",
  auth_provider: "platform",
  provider_family: "anthropic",
  display_name: "AutoGPT",
  auth_method: "deployment",
  credential_id: null,
  backed_by_label: "",
  description: "",
  state: "available",
  selectable: true,
  is_default: true,
  tiers: [],
  limitations: [],
};

export const OWN: AIConnectionOffer = {
  ...PLATFORM,
  offer_id: "codex",
  auth_provider: "codex",
  auth_method: "oauth",
  credential_id: "cred-1",
};

/** What the person's next chat runs on: AutoGPT's own models, or an AI
 *  connection of their own. */
export function serveChatConnections(hasOwnConnection: boolean) {
  const asked = vi.fn();
  server.use(
    getGetV2ListChatConnectionsMockHandler200(() => {
      asked();
      return {
        offers: hasOwnConnection
          ? [{ ...PLATFORM, is_default: false }, OWN]
          : [PLATFORM],
      };
    }),
  );
  return asked;
}

// By what `servePlan` returned: what has to be asked for besides the plan.
const askedAfterPlan = new WeakMap<Mock, Mock>();

/** Acme's plan, and what the person's chats run on: AutoGPT's own models
 *  unless `hasOwnConnection`. Returns what is called each time the plan is asked
 *  for, which `untilPlanDrawn` waits for. */
export function servePlan(
  state: OrgPlanResponse["state"],
  { hasOwnConnection = false } = {},
) {
  const asked = vi.fn();
  server.use(
    getGetV2GetOrganizationPlanMockHandler(() => {
      asked();
      return {
        org_id: "org-acme",
        state,
        tier: state === "none" ? null : "BUSINESS",
        ends_at: state === "none" ? null : DEC_20,
        full_access_until: state === "none" ? null : DEC_20,
        seats: null,
        seats_in_use: null,
        owner_name: "Nicholas",
        can_renew: false,
      };
    }),
  );
  const askedForConnections = serveChatConnections(hasOwnConnection);
  // Somebody's own one counts only while a plan is missing.
  if (hasOwnConnection && (state === "none" || state === "canceled"))
    askedAfterPlan.set(asked, askedForConnections);
  return asked;
}

/** Waits until the plan, and all that is asked for once it is known, has come and
 *  is drawn. Before that nothing is off in any state, so a test that looks earlier
 *  passes whatever the page does. It does too where the person's own connection was
 *  never asked for, or couldn't be read, since chats stay on then: that fails here. */
export async function untilPlanDrawn(asked: Mock, queryClient: QueryClient) {
  // The first wait of a file also covers the page's cold render, which under a
  // loaded machine outlasts the default wait.
  await waitFor(() => expect(asked).toHaveBeenCalled(), { timeout: 10_000 });
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
  // What the chats run on is asked for only after the plan is drawn.
  await act(() => new Promise((resolve) => setTimeout(resolve)));
  const askedForConnections = askedAfterPlan.get(asked);
  if (askedForConnections)
    await waitFor(() => expect(askedForConnections).toHaveBeenCalled());
  // Nothing that is switched on may still be without its answer: a chat's button
  // goes by the connections also for somebody with none of their own.
  await waitFor(() => {
    const unanswered = queryClient
      .getQueryCache()
      .findAll({ type: "active" })
      .filter(({ state }) => state.status === "pending")
      .map(({ queryKey }) => queryKey[0]);
    expect(unanswered).toEqual([]);
    expect(queryClient.isFetching()).toBe(0);
  });
  const unread = queryClient
    .getQueryCache()
    .findAll({ queryKey: ["/api/chat/connections"] })
    .filter(({ state }) => state.status === "error");
  expect(unread).toEqual([]);
}
