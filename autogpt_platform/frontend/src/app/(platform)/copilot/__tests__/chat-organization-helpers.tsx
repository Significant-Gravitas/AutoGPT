import { getGetSubscriptionStatusMockHandler200 } from "@/app/api/__generated__/endpoints/credits/credits.msw";
import { getGetTrialsGetTrialStatusMockHandler200 } from "@/app/api/__generated__/endpoints/trials/trials.msw";
import type { CoPilotUsagePublic } from "@/app/api/__generated__/models/coPilotUsagePublic";
import type { SubscriptionTier } from "@/app/api/__generated__/models/subscriptionTier";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { BackendAPIProvider } from "@/lib/autogpt-server-api/context";
import { server } from "@/mocks/mock-server";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ProActivationProvider } from "@/services/pro-activation/ProActivationProvider";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { trialResponse } from "@/tests/integrations/trial-fixtures";
import {
  QueryClient,
  QueryClientProvider,
  type QueryKey,
} from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { parseAsString, useQueryStates } from "nuqs";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ComponentType, ReactNode } from "react";
import { expect } from "vitest";
import { CopilotChatHost } from "../CopilotChatHost";
import { budgetHandlers } from "./budget-helpers";
import { sessionDetail } from "./sse-helpers";

// Two chats of the same person, one in their personal organization and one in
// Acme's, and what each organization answers.

export const PERSONAL_CHAT = "chat-personal";
export const TEAM_CHAT = "chat-team";
/** From before chats had an organization. */
export const OLD_CHAT = "chat-old";
const CHAT_ORGANIZATION: Record<string, string> = {
  [PERSONAL_CHAT]: PERSONAL.id,
  [TEAM_CHAT]: ACME.id,
};
export const PAY_URL = "https://invoice.stripe.com/i/personal";
export const TEAM_NOTE =
  "Your organization's plan sets this limit. Its owner, admins and billing managers can ask AutoGPT for more.";

export function usage(tier: string, daily: number): CoPilotUsagePublic {
  return {
    tier: tier as SubscriptionTier,
    daily: { percent_used: daily, resets_at: new Date("2099-10-07T00:00:00Z") },
    weekly: { percent_used: 40, resets_at: new Date("2099-10-12T00:00:00Z") },
    reset_cost: 0,
  };
}

export const PAYMENT_FAILED = trialResponse({
  active: false,
  status: "past_due",
  payment_due: { amount_due: 2000, currency: "usd", payment_url: PAY_URL },
});
const NO_TRIAL = trialResponse({ active: false, converted: true });

interface Refusal {
  status: number;
  detail: string;
}
type Answer = CoPilotUsagePublic | Refusal | Promise<CoPilotUsagePublic>;

/** Each organization answers for its own usage, by the one a request names;
 *  no name is the person's personal one, as on the server. */
export function serve({
  personal = usage("PRO", 10),
  team = usage("PRO", 10),
  tier = "PRO",
  trial = NO_TRIAL,
  openChatRead = async () => null,
}: {
  personal?: Answer | (() => Answer);
  team?: Answer | (() => Answer);
  tier?: SubscriptionTier;
  trial?: ReturnType<typeof trialResponse>;
  /** Awaited before a chat is answered; a response answers in its place. */
  openChatRead?: () => Promise<Response | null>;
}) {
  const asked: string[] = [];
  server.use(
    http.get("*/api/chat/sessions/:sessionId", async ({ params }) => {
      const id = String(params.sessionId);
      const instead = await openChatRead();
      return (
        instead ??
        HttpResponse.json({
          ...sessionDetail(),
          id,
          organization_id: CHAT_ORGANIZATION[id] ?? null,
        })
      );
    }),
    http.get("*/api/chat/usage", async ({ request }) => {
      const organization = request.headers.get("X-Org-Id") ?? PERSONAL.id;
      asked.push(organization);
      const answer = organization === ACME.id ? team : personal;
      const body = await (typeof answer === "function" ? answer() : answer);
      return HttpResponse.json(body, {
        status: "status" in body ? body.status : 200,
      });
    }),
    getGetSubscriptionStatusMockHandler200({
      tier,
      monthly_cost: 0,
      tier_costs: { PRO: 5000, MAX: 32000 },
      proration_credit_cents: 0,
    }),
    getGetTrialsGetTrialStatusMockHandler200(trial),
    http.get("*/api/chat/sessions/:sessionId/at-reset", () =>
      HttpResponse.json({ jobs: [] }),
    ),
    http.get("*/api/review/session/*", () => HttpResponse.json([])),
    // Last, since the first handler that matches answers.
    ...budgetHandlers({ usage: usage("PRO", 0) }),
  );
  return { asked };
}

export function workIn(open: typeof ACME, orgs = [PERSONAL, ACME]) {
  useOrgTeamStore.setState({
    activeOrgID: open.id,
    personalOrgID: PERSONAL.id,
    orgs,
    isLoaded: true,
  });
}

export function chatLink(chat: string) {
  return {
    sessionId: chat,
    organizationId: CHAT_ORGANIZATION[chat],
    teamId: "__org_home__",
  };
}

/** The chat the link names, keyed by it as `CopilotPage` mounts it, and links
 *  to both chats, as in the sidebar. */
function Chats() {
  const [{ sessionId }, open] = useQueryStates({
    sessionId: parseAsString,
    organizationId: parseAsString,
    teamId: parseAsString,
  });
  return (
    <>
      <button onClick={() => void open(chatLink(PERSONAL_CHAT))}>
        Personal chat
      </button>
      <button onClick={() => void open(chatLink(TEAM_CHAT))}>Team chat</button>
      <CopilotChatHost
        key={sessionId}
        droppedFiles={[]}
        onDroppedFilesConsumed={() => {}}
      />
    </>
  );
}

export function openChat(
  chat: string,
  {
    link = chatLink(chat),
    around = ({ children }) => <>{children}</>,
  }: {
    link?: Record<string, string>;
    /** What the app renders around the page. */
    around?: ComponentType<{ children: ReactNode }>;
  } = {},
) {
  const Around = around;
  // As in the app, an answer stays fresh in the cache between chats.
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
  });
  render(
    <QueryClientProvider client={client}>
      <NuqsTestingAdapter searchParams={link} hasMemory>
        <BackendAPIProvider>
          <OnboardingProvider>
            <TooltipProvider>
              <ProActivationProvider>
                <Around>
                  <Chats />
                </Around>
                <Toaster />
              </ProActivationProvider>
            </TooltipProvider>
          </OnboardingProvider>
        </BackendAPIProvider>
      </NuqsTestingAdapter>
    </QueryClientProvider>,
  );
  return client;
}

/** Waits until the page has had what these queries answered, so that what it
 *  doesn't show, it chose not to. */
export async function whenAnswered(client: QueryClient, queryKey: QueryKey) {
  await waitFor(() => {
    const [query] = client.getQueryCache().findAll({ queryKey });
    expect(query?.state.status).toBe("success");
  });
  await settle();
}

/** Lets what is already on its way reach the page. */
export async function settle() {
  await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
}
