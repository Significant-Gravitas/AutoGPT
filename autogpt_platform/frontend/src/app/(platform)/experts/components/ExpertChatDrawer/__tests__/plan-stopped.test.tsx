import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import {
  RUNNING,
  servePlan,
  STOPPED,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import {
  serve,
  TEAM_CHAT,
  usage,
} from "@/app/(platform)/copilot/__tests__/chat-organization-helpers";
import { sessionDetail } from "@/app/(platform)/copilot/__tests__/sse-helpers";
import { resetCopilotChatRegistry } from "@/app/(platform)/copilot/copilotChatRegistry";
import { useCopilotStreamStore } from "@/app/(platform)/copilot/copilotStreamStore";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { setTrialUser } from "@/tests/integrations/trial-fixtures";

import { ExpertChatDrawer } from "../ExpertChatDrawer";

// An expert's chat beside the page goes by the plan as an open chat does.

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "test-user" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));

const LINE = /^Acme('s plan| has no plan)/;
const HINTS: Record<string, string> = {
  ended: "Chats start again when the plan is renewed",
  none: "Chats start when Acme has a plan",
  canceled: "Chats start again when Acme has a plan",
};

beforeEach(() => {
  resetCopilotChatRegistry();
  useCopilotStreamStore.getState().resetAll();
  setTrialUser("test-user");
  openCompany();
  // First: it answers for the AI connections too, which each test's plan does.
  serve({ team: usage("NO_TIER", 100) });
  server.use(getGetV2ListOrganizationMembersMockHandler([]));
});

afterEach(() => {
  useAuthStore.setState({ user: null, hasLoadedUser: false });
  leaveCompany();
});

interface DrawerArgs {
  // What the open chat runs on; none leaves the drawer on a new chat.
  chatRunsOn?: "platform" | "codex";
}

function openDrawer({ chatRunsOn }: DrawerArgs = {}) {
  server.use(
    http.get("*/api/chat/sessions", () =>
      HttpResponse.json({
        sessions: chatRunsOn
          ? [
              {
                id: TEAM_CHAT,
                created_at: "2026-05-13T00:00:00Z",
                updated_at: "2026-05-13T00:00:00Z",
                is_processing: false,
                organization_id: "org-acme",
              },
            ]
          : [],
        total: chatRunsOn ? 1 : 0,
      }),
    ),
    http.get("*/api/chat/sessions/:sessionId", ({ params }) =>
      HttpResponse.json({
        ...sessionDetail({
          metadata: {
            dry_run: false,
            builder_graph_id: null,
            llm_auth_provider: chatRunsOn,
          },
        }),
        id: String(params.sessionId),
        organization_id: "org-acme",
      }),
    ),
  );
  render(
    <ExpertChatDrawer
      target={{
        // Otto's drawer starts anew; an expert's opens the latest chat.
        expertId: chatRunsOn ? "expert-zara" : null,
        name: "Zara",
        role: "GTM Strategist",
        avatarUrl: null,
        organizationId: "org-acme",
      }}
      onClose={() => undefined}
    />,
  );
}

function box() {
  return screen.findByRole("textbox", { name: /chat message input/i });
}

it.each(STOPPED)(
  "an open chat's box is off, with the line joined to it (%s)",
  async (state, reason) => {
    servePlan(state);
    openDrawer({ chatRunsOn: "platform" });

    expect(await screen.findByText(LINE)).toBeDefined();
    expect(await box()).toHaveProperty("disabled", true);
    expect(await box()).toHaveProperty("placeholder", HINTS[state]);

    const newTask = screen.getByRole("button", { name: "New task" });
    expect(newTask).toHaveProperty("disabled", true);
    await userEvent.hover(newTask.parentElement!);
    expect((await screen.findByRole("tooltip")).textContent).toBe(reason);
  },
);

it.each(STOPPED)("a new chat's box is off too (%s)", async (state) => {
  servePlan(state);
  openDrawer();

  expect(await screen.findByText(LINE)).toBeDefined();
  expect(await box()).toHaveProperty("disabled", true);
  // It hasn't begun, so there is nothing in it to read.
  expect(screen.queryByText(/This chat is open to read/)).toBeNull();
});

it.each(["none", "canceled"] as const)(
  "a chat on the person's own AI connection goes on, but takes no files (%s)",
  async (state) => {
    servePlan(state, { hasOwnConnection: true });
    openDrawer({ chatRunsOn: "codex" });

    await waitFor(() =>
      expect(screen.getByLabelText("New task")).toHaveProperty(
        "disabled",
        false,
      ),
    );
    const message = await box();
    await userEvent.click(
      screen.getByRole("button", { name: "Add files and more" }),
    );
    expect(
      (await screen.findAllByText(/^Files can be added/)).length,
    ).toBeGreaterThan(0);
    expect(message).toHaveProperty("disabled", false);
    expect(screen.queryByText(LINE)).toBeNull();
  },
);

it("an ended plan stops a chat on the person's own AI connection as well", async () => {
  servePlan("ended", { hasOwnConnection: true });
  openDrawer({ chatRunsOn: "codex" });

  expect(await screen.findByText(LINE)).toBeDefined();
  expect(await box()).toHaveProperty("disabled", true);
});

it("the open chat's connection decides, not the next one's", async () => {
  servePlan("none", { hasOwnConnection: true });
  openDrawer({ chatRunsOn: "platform" });

  expect(await screen.findByText(LINE)).toBeDefined();
  expect(await box()).toHaveProperty("disabled", true);
  expect(screen.getByLabelText("New task")).toHaveProperty("disabled", false);
});

it.each(RUNNING)("nothing is off while the plan is %s", async (state) => {
  const asked = servePlan(state);
  openDrawer({ chatRunsOn: "platform" });

  await waitFor(() => expect(asked).toHaveBeenCalled());
  await waitFor(async () =>
    expect(await box()).toHaveProperty("disabled", false),
  );
  expect(screen.queryByText(LINE)).toBeNull();
});
