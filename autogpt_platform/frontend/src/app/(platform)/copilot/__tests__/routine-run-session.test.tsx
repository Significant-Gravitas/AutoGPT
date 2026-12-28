import { render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { parseAsString, useQueryState } from "nuqs";
import { type ReactElement, useState } from "react";
import { getGetV2ListChatTransportsMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { OutputMedia } from "@/components/contextual/OutputRenderers/components/OutputMedia";
import { server } from "@/mocks/mock-server";
import { LiveOnly } from "@/providers/known-pictures/known-pictures";
import {
  assistantTextChunks,
  copilotResumeHandler,
  createStreamHold,
} from "@/tests/integrations/copilot-sse";
import { useOrgTeamStore } from "@/services/org-team/store";
import { CopilotPage } from "../CopilotPage";
import { useCopilotUIStore } from "../store";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  clickStop,
  copilotStreamSequenceHandler,
  renderHost,
  resetChatRuntimes,
  sessionDetail,
  type SessionOverride,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
  typeAndSend,
} from "./sse-helpers";
import { RoutineRunNotice } from "../components/ChatContainer/components/RoutineRunNotice";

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

vi.mock("@/services/feature-flags/use-get-flag", async (importActual) => ({
  ...(await importActual<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: () => false,
}));

// The panel stands beside the chat's host. This shows what a file in it would get.
vi.mock("../components/ArtifactPanel/ArtifactPanel", () => ({
  ArtifactPanel: ({ sessionId }: { sessionId?: string | null }) => (
    <div data-testid="beside" data-kept={useState(sessionId)[0]}>
      <OutputMedia src={PICTURE} kind="image">
        {/* eslint-disable-next-line @next/next/no-img-element -- stands for a picture in a file */}
        <img src={PICTURE} alt="" />
      </OutputMedia>
      <LiveOnly instead="Its text">At work</LiveOnly>
    </div>
  ),
}));

const ASKS = "What else can I help with?";
const PICTURE = "https://pictures.example/a.png?x=1";
const HISTORY = [
  { role: "user", content: "Sum up the week.", sequence: 1 },
  {
    role: "assistant",
    content: `Two new ones. ![chart](${PICTURE})`,
    sequence: 2,
  },
];

function openSession(
  isRun: boolean,
  ui?: ReactElement,
  more: SessionOverride = {},
) {
  renderHost({
    ui,
    sessionOverride: {
      ...more,
      messages: HISTORY,
      metadata: {
        dry_run: false,
        builder_graph_id: null,
        team_routine_run: isRun,
      },
    },
  });
}

beforeEach(() => {
  resetChatRuntimes();
  useOrgTeamStore.setState({ activeOrgID: "org-1", isLoaded: true });
});
afterEach(() => {
  resetChatRuntimes();
  useCopilotUIStore.setState({ chatBegunHere: null, chatThatIsNoRun: null });
  useOrgTeamStore.setState({ activeOrgID: null, isLoaded: false });
});

describe("a run of a routine opened on the copilot page", () => {
  it("is read only, and links to another site's picture", async () => {
    openSession(true);

    const notice = await screen.findByTestId("routine-run-notice", undefined, {
      timeout: 5000,
    });
    expect(notice.textContent).toContain("nobody can write in it");
    expect(screen.queryByPlaceholderText(ASKS)).toBeNull();
    await screen.findByText("chart");
    expect(document.querySelector(`img[src="${PICTURE}"]`)).toBeNull();
    expect(
      document.querySelector('[data-streamdown="link"]')?.textContent,
    ).toBe("chart");
  });
});

describe("a run that is still going", () => {
  it("is stopped from its chat", async () => {
    const { hold, release } = createStreamHold(4);
    let stops = 0;
    server.use(
      copilotResumeHandler({
        baseUrl: TEST_BACKEND_BASE_URL,
        sessionId: TEST_SESSION_ID,
        chunks: assistantTextChunks("So far."),
        hold,
      }),
    );
    openSession(true, undefined, {
      active_stream: {
        turn_id: "turn-1",
        last_message_id: "msg-prev",
        started_at: "2026-12-27T09:00:00Z",
      },
    });
    server.use(
      http.post(`*/api/chat/sessions/${TEST_SESSION_ID}/cancel`, () => {
        stops += 1;
        return HttpResponse.json({ cancelled: true, reason: null });
      }),
    );
    try {
      await screen.findByText(/still going/, undefined, { timeout: 5000 });
      await clickStop();
      await waitFor(() => expect(stops).toBe(1));
    } finally {
      release();
    }
  });
});

describe("what stands beside the chat", () => {
  it.each([true, false])(
    "asks no other site for anything in a run: %s",
    async (isRun) => {
      openSession(isRun, <CopilotPage />);
      const beside = await screen.findByTestId("beside", undefined, {
        timeout: 5000,
      });
      // Until the chat is read it could be a run.
      await waitFor(
        () =>
          expect(beside.querySelector("img") !== null, "a picture").toBe(
            !isRun,
          ),
        { timeout: 5000 },
      );
      expect(beside.textContent).toContain(isRun ? "Its text" : "At work");
      if (isRun) {
        await screen.findByTestId("routine-run-notice");
        expect(beside.querySelector("img")).toBeNull();
      }
    },
  );
});

describe("another chat opened after it", () => {
  function PageWithALink() {
    const [, setSessionId] = useQueryState("sessionId", parseAsString);
    return (
      <>
        <button onClick={() => void setSessionId(TEST_SESSION_ID)}>One</button>
        <button onClick={() => void setSessionId("another")}>Another</button>
        <CopilotPage />
      </>
    );
  }

  it("gets a panel of its own, which keeps no file of the run", async () => {
    renderHost({
      newChat: true,
      ui: <PageWithALink />,
      sessionResponse: http.get("*/api/chat/sessions/:id", ({ params }) =>
        HttpResponse.json({ ...sessionDetail(), id: String(params.id) }),
      ),
    });
    for (const [name, id] of [
      ["One", TEST_SESSION_ID],
      ["Another", "another"],
    ]) {
      await userEvent.click(await screen.findByRole("button", { name }));
      await waitFor(
        () => expect(screen.getByTestId("beside").dataset.kept).toBe(id),
        { timeout: 5000 },
      );
    }
  });
});

describe("a chat begun here", () => {
  // Through the page, which mounts the chat's host anew once the chat has its id.
  it("is known to be no run before it is read", async () => {
    let release = () => {};
    const released = new Promise<void>((resolve) => {
      release = resolve;
    });
    let isRead = false;
    server.use(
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
      http.post("*/api/chat/sessions", () =>
        HttpResponse.json(sessionDetail()),
      ),
      copilotStreamSequenceHandler({
        baseUrl: TEST_BACKEND_BASE_URL,
        sessionId: TEST_SESSION_ID,
        chunksPerTurn: [assistantTextChunks(`Look ![chart](${PICTURE})`)],
      }),
    );
    renderHost({
      newChat: true,
      ui: <CopilotPage />,
      sessionResponse: http.get("*/api/chat/sessions/:id", async () => {
        await released;
        isRead = true;
        return HttpResponse.json(sessionDetail());
      }),
    });
    try {
      await typeAndSend("Show me");
      const beside = await screen.findByTestId("beside", undefined, {
        timeout: 5000,
      });
      await waitFor(() => expect(beside.querySelector("img")).not.toBeNull());
      expect(isRead).toBe(false);
    } finally {
      release();
    }
    await screen.findByAltText("chart", undefined, { timeout: 5000 });
  });
});

describe("the notice in a run", () => {
  it("offers to stop it only while it is going", async () => {
    const onStop = vi.fn();
    const { rerender } = render(<RoutineRunNotice isRunning onStop={onStop} />);
    await userEvent.click(screen.getByRole("button", { name: "Stop" }));
    expect(onStop).toHaveBeenCalledOnce();

    rerender(<RoutineRunNotice isRunning={false} onStop={onStop} />);
    expect(screen.queryByRole("button")).toBeNull();
  });
});

describe("another chat", () => {
  it("takes messages and draws the picture", async () => {
    openSession(false);

    await screen.findByAltText("chart", undefined, { timeout: 5000 });
    expect(document.querySelector(`img[src="${PICTURE}"]`)).not.toBeNull();
    expect(screen.queryByPlaceholderText(ASKS)).not.toBeNull();
    expect(screen.queryByTestId("routine-run-notice")).toBeNull();
  });
});
