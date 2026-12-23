import {
  CONTINUED,
  serveChatAwaitingApproval,
} from "@/app/(platform)/copilot/__tests__/continued-turn-helpers";
import { TEST_BACKEND_BASE_URL } from "@/app/(platform)/copilot/__tests__/sse-helpers";
import { folder } from "@/app/(platform)/copilot/components/ApprovalQueue/__tests__/fixtures";
import { useHeldAnswersStore } from "@/app/(platform)/copilot/components/ApprovalQueue/heldAnswersStore";
import { resetCopilotChatRegistry } from "@/app/(platform)/copilot/copilotChatRegistry";
import {
  getGetV2ListChatTransportsMockHandler,
  getPostV2CreateSessionMockHandler,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { server } from "@/mocks/mock-server";
import { render, screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, expect, it, vi } from "vitest";
import { BuilderChatPanel } from "../BuilderChatPanel";

vi.mock("@/services/environment", async (importActual) => {
  const actual = await importActual<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: {
      ...actual.environment,
      getAGPTServerBaseUrl: () => TEST_BACKEND_BASE_URL,
    },
  };
});

vi.mock("@/app/(platform)/copilot/helpers", async (importActual) => {
  const actual =
    await importActual<typeof import("@/app/(platform)/copilot/helpers")>();
  return {
    ...actual,
    getCopilotAuthHeaders: async () => ({ "x-test-auth": "yes" }),
  };
});

const CHAT = "builder-chat-1";

afterEach(() => {
  resetCopilotChatRegistry();
  useHeldAnswersStore.setState({ answers: {} });
});

it("answering a card in the builder chat goes on with the reply", async () => {
  const chat = serveChatAwaitingApproval({ id: CHAT });
  let waiting = [{ ...folder("a", "Q3 reports"), session_id: CHAT }];
  server.use(
    getGetV2ListChatTransportsMockHandler({
      transports: [
        {
          auth_provider: "platform",
          credential_id: null,
          label: "AutoGPT",
          available: true,
          default: true,
        },
      ],
    }),
    getPostV2CreateSessionMockHandler({
      id: CHAT,
      created_at: "2026-10-12T00:00:00Z",
      user_id: "user-1",
    }),
    http.get(`*/api/review/session/${CHAT}/answered`, () =>
      HttpResponse.json([]),
    ),
    http.get(`*/api/review/session/${CHAT}`, () => HttpResponse.json(waiting)),
    http.post("*/api/review/action", () => {
      waiting = [];
      chat.startTurn();
      return HttpResponse.json({
        approved_count: 1,
        rejected_count: 0,
        failed_count: 0,
        awaiting_other_cards: false,
      });
    }),
  );
  const user = userEvent.setup();
  render(
    <NuqsTestingAdapter hasMemory searchParams="?flowID=graph-saved">
      <BuilderChatPanel />
    </NuqsTestingAdapter>,
  );
  await user.click(screen.getByLabelText("Chat with builder"));

  const panel = await screen.findByRole("complementary", {
    name: "Builder chat panel",
  });
  await within(panel).findByRole("heading", {
    name: "Create library folder Q3 reports",
  });
  await user.click(within(panel).getByRole("button", { name: "Approve" }));

  expect(await within(panel).findByText(CONTINUED)).toBeDefined();
});
