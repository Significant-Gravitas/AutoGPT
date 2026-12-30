import {
  getGetV2ListChatTransportsMockHandler200,
  getPostV2CreateSessionResponseMock200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { makeDashboard } from "@/app/(platform)/home/__tests__/heldItems";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  assistantTextChunks,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { cleanup, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { deploymentOffer } from "../components/ChatInput/components/__tests__/maxUpgradeFixtures";
import { useCopilotStreamStore } from "../copilotStreamStore";
import { useCopilotUIStore } from "../store";
import {
  renderHost,
  resetChatRuntimes,
  sessionDetail,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
  typeAndSend,
} from "./sse-helpers";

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

vi.mock("../helpers", async (importActual) => {
  const actual = await importActual<typeof import("../helpers")>();
  return {
    ...actual,
    getCopilotAuthHeaders: async () => ({ "x-test-auth": "yes" }),
  };
});

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ isUserLoading: false, isLoggedIn: true }),
}));

const TEAM_LOCK =
  "This organization's plan doesn't include Advanced. Ask its owner about adding it.";
const PERSONAL_LOCK = "A Max plan or higher is required for Advanced.";

function offer(lock: string | null) {
  const base = deploymentOffer();
  return {
    ...base,
    tiers: base.tiers.map((tier) =>
      tier.tier === "advanced"
        ? { ...tier, selectable: !lock, lock_reason: lock }
        : tier,
    ),
  };
}

// The server as it answers for each organization: the team's plan in Acme, the
// person's own anywhere else, one named by no header included.
function serve(locks: { acme: string | null; own: string | null }) {
  const sent: { model: unknown }[] = [];
  const asked: (string | null)[] = [];
  server.use(
    http.get(/\/api\/proxy\/api\/home(?:\?.*)?$/, () =>
      HttpResponse.json(makeDashboard([])),
    ),
    getGetV2ListChatTransportsMockHandler200({
      transports: [
        {
          auth_provider: "platform",
          credential_id: null,
          label: "AutoGPT Platform",
          available: true,
          default: true,
        },
      ],
    }),
    http.get("*/api/chat/connections", ({ request }) => {
      const org = request.headers.get("X-Org-Id");
      asked.push(org);
      return HttpResponse.json({
        offers: [offer(org === ACME.id ? locks.acme : locks.own)],
      });
    }),
    http.post("*/api/chat/sessions", () =>
      HttpResponse.json(
        getPostV2CreateSessionResponseMock200({ id: TEST_SESSION_ID }),
      ),
    ),
    http.post(
      `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${TEST_SESSION_ID}/stream`,
      async ({ request }) => {
        sent.push((await request.json()) as { model: unknown });
        return streamSseResponse(assistantTextChunks("On it."), {
          abortSignal: request.signal,
        });
      },
    ),
  );
  return { sent, asked };
}

beforeEach(() => {
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  window.localStorage.clear();
  useCopilotUIStore.setState({
    initialPrompt: null,
    copilotLlmAuth: null,
    copilotLlmModel: "standard",
  });
  useOrgTeamStore.setState({
    activeOrgID: ACME.id,
    activeTeamID: null,
    orgs: [PERSONAL, ACME],
    teams: [],
    isLoaded: true,
  });
});

afterEach(() => {
  cleanup();
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
});

function renderNewChat() {
  renderHost({
    newChat: true,
    // The new chat's own answer, which names its organization, comes late.
    sessionResponse: http.get("*/api/chat/sessions/:id", async () => {
      await delay(200);
      return HttpResponse.json({
        ...sessionDetail(),
        organization_id: ACME.id,
        team_id: null,
      });
    }),
  });
}

describe("a new chat in a team organization", { timeout: 15_000 }, () => {
  it("offers and sends Advanced to a member with no plan when the team's has it", async () => {
    const { sent, asked } = serve({ acme: null, own: PERSONAL_LOCK });
    renderNewChat();

    await userEvent.click(
      await screen.findByRole("button", { name: /^Model tier Balanced/ }),
    );
    await userEvent.click(
      await screen.findByRole("radio", { name: /^Advanced/ }),
    );
    expect(screen.queryByText(PERSONAL_LOCK)).toBeNull();
    await userEvent.keyboard("{Escape}");
    await screen.findByRole("button", { name: /^Model tier Advanced/ });
    await typeAndSend("plan the launch");

    await waitFor(() => expect(sent.map((s) => s.model)).toEqual(["advanced"]));
    expect(new Set(asked)).toEqual(new Set([ACME.id]));
  });

  it("shows and sends Balanced to a personal Max holder when the team's plan lacks Advanced", async () => {
    const { sent, asked } = serve({ acme: TEAM_LOCK, own: null });
    useCopilotUIStore.getState().setCopilotLlmModel("advanced");
    renderNewChat();

    await userEvent.click(
      await screen.findByRole("button", { name: /^Model tier Balanced/ }),
    );
    expect(await screen.findByText(TEAM_LOCK)).toBeDefined();
    await userEvent.keyboard("{Escape}");
    await typeAndSend("plan the launch");

    await waitFor(() => expect(sent.map((s) => s.model)).toEqual(["standard"]));
    expect(new Set(asked)).toEqual(new Set([ACME.id]));
    expect(useCopilotUIStore.getState().copilotLlmModel).toBe("advanced");
  });
});

describe("an open chat that names no organization", () => {
  it("goes by the organization its request named, not the personal one", async () => {
    const { sent, asked } = serve({ acme: TEAM_LOCK, own: null });
    useCopilotUIStore.getState().setCopilotLlmModel("advanced");
    renderHost();

    await waitFor(() => expect(asked).not.toEqual([]));
    await typeAndSend("plan the launch");

    await waitFor(() => expect(sent.map((s) => s.model)).toEqual(["standard"]));
    expect(new Set(asked)).toEqual(new Set([ACME.id]));
  });
});

// Someone saved Advanced, opens the page and sends before it knows what their
// plan there allows. The server refuses a locked Advanced outright.
describe("a send before the offers have loaded", { timeout: 15_000 }, () => {
  function serveOffersLate(respond: () => Response) {
    const { sent } = serve({ acme: null, own: null });
    const offers = Promise.withResolvers<void>();
    const asked = vi.fn();
    server.use(
      http.get("*/api/chat/connections", async () => {
        asked();
        await offers.promise;
        return respond();
      }),
    );
    useCopilotUIStore.getState().setCopilotLlmModel("advanced");
    return { sent, asked, answer: offers.resolve };
  }

  const inAcme = { ...sessionDetail(), organization_id: ACME.id };
  const openChat = () =>
    renderHost({
      sessionResponse: http.get("*/api/chat/sessions/:id", () =>
        HttpResponse.json(inAcme),
      ),
    });

  it.each([
    ["Balanced where the plan locks Advanced", TEAM_LOCK, "standard"],
    ["Advanced where the plan has it", null, "advanced"],
  ])(
    "waits for them in an open chat, then goes out on %s",
    async (_tier, lock, model) => {
      const { sent, asked, answer } = serveOffersLate(() =>
        HttpResponse.json({ offers: [offer(lock)] }),
      );
      openChat();
      await typeAndSend("plan the launch");
      await waitFor(() => expect(asked).toHaveBeenCalled());
      expect(sent).toEqual([]);

      answer();

      await waitFor(() => expect(sent.map((s) => s.model)).toEqual([model]));
      expect(await screen.findByText("On it.")).toBeDefined();
      expect(useCopilotUIStore.getState().copilotLlmModel).toBe("advanced");
    },
  );

  it("waits for them in a new chat too", async () => {
    const { sent, asked, answer } = serveOffersLate(() =>
      HttpResponse.json({ offers: [offer(TEAM_LOCK)] }),
    );
    const opened = vi.fn();
    renderHost({
      newChat: true,
      sessionResponse: http.get("*/api/chat/sessions/:id", () => {
        opened();
        return HttpResponse.json(inAcme);
      }),
    });
    await typeAndSend("plan the launch");
    await waitFor(() => expect(asked).toHaveBeenCalled());
    await waitFor(() => expect(opened).toHaveBeenCalled());
    expect(sent).toEqual([]);

    answer();

    await waitFor(() => expect(sent.map((s) => s.model)).toEqual(["standard"]));
  });

  it("goes out on the saved choice when they can't be read", async () => {
    const { sent, answer } = serveOffersLate(() =>
      HttpResponse.json({ detail: "no" }, { status: 500 }),
    );
    openChat();
    await typeAndSend("plan the launch");

    answer();

    await waitFor(() => expect(sent.map((s) => s.model)).toEqual(["advanced"]));
  });

  it("doesn't wait for someone on Balanced", async () => {
    const { sent, answer } = serveOffersLate(() =>
      HttpResponse.json({ offers: [offer(null)] }),
    );
    useCopilotUIStore.getState().setCopilotLlmModel("standard");
    openChat();
    await typeAndSend("plan the launch");

    await waitFor(() => expect(sent.map((s) => s.model)).toEqual(["standard"]));
    answer();
  });

  // A new chat opens with an empty composer while its first message waits.
  function serveSecondMessage(pending: () => Response) {
    const { answer } = serveOffersLate(() =>
      HttpResponse.json({ offers: [offer(TEAM_LOCK)] }),
    );
    const log: string[] = [];
    const firstAnswer = Promise.withResolvers<void>();
    const session = `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${TEST_SESSION_ID}`;
    server.use(
      http.post(`${session}/stream`, async ({ request }) => {
        const { message } = (await request.json()) as { message: string };
        log.push(`sent ${message}`);
        if (message === "first") await firstAnswer.promise;
        return streamSseResponse(
          assistantTextChunks(`Re ${message}`, {
            messageId: `re-${message}`,
            textPartId: `text-${message}`,
          }),
          { abortSignal: request.signal },
        );
      }),
      http.post(`${session}/messages/pending`, async ({ request }) => {
        const { message } = (await request.json()) as { message: string };
        log.push(`queued ${message}`);
        return pending();
      }),
    );
    renderHost({
      newChat: true,
      sessionResponse: http.get("*/api/chat/sessions/:id", () =>
        HttpResponse.json(inAcme),
      ),
    });
    return { log, answer, answerFirst: firstAnswer.resolve };
  }

  const composer = () =>
    screen.getByLabelText<HTMLTextAreaElement>(/chat message input/i);

  async function sendFirstThenType(text: string) {
    await typeAndSend("first");
    await waitFor(() => expect(composer().value).toBe(""));
    await waitFor(() => expect(composer().disabled).toBe(false));
    await userEvent.type(composer(), text);
  }

  it("sends a second message after the first one's answer", async () => {
    const { log, answer, answerFirst } = serveSecondMessage(() =>
      HttpResponse.json({ detail: "no active turn" }, { status: 409 }),
    );
    await sendFirstThenType("second");
    await userEvent.keyboard("{Enter}");
    await waitFor(() => expect(composer().value).toBe(""));
    expect(log).toEqual([]);

    answer();

    await waitFor(() =>
      expect(new Set(log)).toEqual(new Set(["sent first", "queued second"])),
    );
    await delay(200);
    expect(log).not.toContain("sent second");
    answerFirst();
    expect(await screen.findByText("Re second")).toBeDefined();
    expect(screen.getByText("Re first")).toBeDefined();
    expect(log.filter((entry) => entry.startsWith("sent"))).toEqual([
      "sent first",
      "sent second",
    ]);
  });

  it("queues a second message into the first one's turn", async () => {
    const { log, answer, answerFirst } = serveSecondMessage(() =>
      HttpResponse.json({
        buffer_length: 1,
        max_buffer_length: 10,
        turn_in_flight: true,
      }),
    );
    await sendFirstThenType("second");
    await userEvent.keyboard("{Enter}");

    answer();
    await waitFor(() => expect(log).toContain("queued second"));
    answerFirst();

    expect(await screen.findByText("Re first")).toBeDefined();
    expect(log).not.toContain("sent second");
  });

  it("gives a second message with a file back to the composer", async () => {
    const { log, answer, answerFirst } = serveSecondMessage(() =>
      HttpResponse.json({ detail: "no active turn" }, { status: 409 }),
    );
    await sendFirstThenType("read this");
    const picker =
      document.querySelector<HTMLInputElement>('input[type="file"]');
    await userEvent.upload(
      picker!,
      new File(["notes"], "notes.txt", { type: "text/plain" }),
    );
    expect(await screen.findByText("notes.txt")).toBeDefined();
    await userEvent.click(composer());
    await userEvent.keyboard("{Enter}");
    await waitFor(() => expect(composer().value).toBe(""));

    answer();

    await waitFor(() => expect(composer().value).toBe("read this"));
    expect(screen.getByText("notes.txt")).toBeDefined();
    answerFirst();
    expect(await screen.findByText("Re first")).toBeDefined();
    expect(log).toEqual(["sent first"]);
  });
});
