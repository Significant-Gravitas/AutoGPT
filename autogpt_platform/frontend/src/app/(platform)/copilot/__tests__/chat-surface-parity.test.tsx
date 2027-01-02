import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, sep } from "node:path";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  act,
  cleanup,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { servePlan } from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import type { UIDataTypes, UIMessage, UITools } from "ai";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import { BuilderChatPanel } from "@/app/(platform)/build/components/BuilderChatPanel/BuilderChatPanel";
import { useBuilderChatPanel } from "@/app/(platform)/build/components/BuilderChatPanel/useBuilderChatPanel";
import { InterviewChat } from "@/app/(no-navbar)/onboarding/steps/InterviewStep/components/InterviewChat";
import { MemoryChatPanel } from "@/app/(platform)/settings/memory/components/MemoryChatPanel/MemoryChatPanel";
import { ExpertChatDrawer } from "@/app/(platform)/experts/components/ExpertChatDrawer/ExpertChatDrawer";
import { useExpertChatDrawer } from "@/app/(platform)/experts/components/ExpertChatDrawer/useExpertChatDrawer";
import {
  getGetV2GetPendingReviewsForChatSessionMockHandler,
  getGetV2GetPendingReviewsForExecutionMockHandler,
} from "@/app/api/__generated__/endpoints/executions/executions.msw";
import { server } from "@/mocks/mock-server";
import { ChatContainer } from "../components/ChatContainer/ChatContainer";
import {
  CARD_FIXTURES,
  MAIN_CHAT_CARD_TYPES,
  transcriptFor,
} from "./chatSurfaceFixtures";

const voice = vi.hoisted(() => ({ isOn: false }));

vi.mock("@/app/(platform)/copilot/components/ChatInput/ChatInput", () => ({
  ChatInput: ({ sessionId }: { sessionId?: string | null }) => (
    <textarea aria-label="Chat input" data-session={sessionId} />
  ),
}));

vi.mock(
  "@/app/(platform)/copilot/components/UsageLimits/useIsUsageLimitReached",
  () => ({ useIsUsageLimitReached: () => false }),
);

vi.mock("@/services/feature-flags/use-get-flag", async (importActual) => ({
  ...(await importActual<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: () => voice.isOn,
}));

vi.mock(
  "@/app/(platform)/build/components/BuilderChatPanel/useBuilderChatPanel",
  () => ({ useBuilderChatPanel: vi.fn() }),
);

vi.mock(
  "@/app/(platform)/experts/components/ExpertChatDrawer/useExpertChatDrawer",
  () => ({ useExpertChatDrawer: vi.fn() }),
);

type Messages = UIMessage<unknown, UIDataTypes, UITools>[];

const SESSION_ID = "parity-session";
const CARD_ROW_ID = "parity-assistant-1";
const SRC = join(__dirname, "..", "..", "..", "..");

interface Surface {
  name: string;
  /** The host that renders ChatMessagesContainer, relative to src/. */
  host: string;
  mount: (messages: Messages, organizationId?: string) => void;
  /** Cards this surface shows its own way on purpose, each with the text it
   *  shows in their place. */
  ownCards?: Record<string, RegExp>;
  /** The surface shows every message's words as plain text, so only the
   *  card's own row is compared. */
  plainText?: boolean;
  /** Cards this surface leaves out on purpose: nothing of theirs shows. */
  hidesCard?: (type: string) => boolean;
  /** The surface leaves every message's footer off on purpose: the turn's
   *  time and work line, and its buttons. */
  hidesFooters?: boolean;
}

const MAIN: Surface = {
  name: "main chat",
  host: "app/(platform)/copilot/components/ChatContainer/ChatContainer.tsx",
  mount: (messages, organizationId) =>
    render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        messages={messages}
        status="ready"
        error={undefined}
        sessionId={SESSION_ID}
        sessionOrganizationId={organizationId}
        isLoadingSession={false}
        isCreatingSession={false}
        onCreateSession={vi.fn()}
        onSend={vi.fn()}
        onStop={vi.fn()}
      />,
    ),
};

/** Every chat that isn't the full-screen one. Each must render every card
 *  exactly as the main chat does. */
const OTHER_SURFACES: Surface[] = [
  {
    name: "memory settings chat",
    host: "app/(platform)/settings/memory/components/MemoryChatPanel/MemoryChatPanel.tsx",
    mount: (messages, organizationId) =>
      render(
        <MemoryChatPanel
          scopeName="Otto"
          isOpen
          isStarting={false}
          startError={false}
          sessionId={SESSION_ID}
          organizationId={organizationId ?? null}
          messages={messages}
          status="ready"
          error={undefined}
          queuedMessages={[]}
          isTurnSettling={false}
          onSend={async () => {}}
          onBackendTurn={vi.fn()}
          onStop={vi.fn()}
          onRetry={vi.fn()}
          onClose={vi.fn()}
        />,
      ),
  },
  {
    name: "builder chat",
    host: "app/(platform)/build/components/BuilderChatPanel/BuilderChatPanel.tsx",
    mount: (messages, organizationId) => {
      vi.mocked(useBuilderChatPanel).mockReturnValue({
        isOpen: true,
        handleToggle: vi.fn(),
        sessionId: SESSION_ID,
        messages,
        status: "ready",
        error: undefined,
        stop: vi.fn(),
        onSend: vi.fn(),
        queuedMessages: [],
        isTurnSettling: false,
        isBootstrapping: false,
        chatPlan: {
          isOff: false,
          offReason: null,
          hint: null,
          isLoading: false,
        },
        revertTargetVersion: null,
        handleRevert: vi.fn(),
        bindError: null,
        bootstrapError: null,
        retryBind: vi.fn(),
        retryBootstrap: vi.fn(),
        tenantScope: {
          organizationId: organizationId ?? null,
          teamId: null,
          isReady: true,
        },
      } as unknown as ReturnType<typeof useBuilderChatPanel>);
      render(<BuilderChatPanel />);
    },
  },
  {
    name: "team expert chat drawer",
    host: "app/(platform)/experts/components/ExpertChatDrawer/ExpertChatDrawer.tsx",
    mount: (messages, organizationId) => {
      vi.mocked(useExpertChatDrawer).mockReturnValue({
        sessionId: SESSION_ID,
        chatScope: { organizationId: organizationId ?? null, teamId: null },
        startNewThread: vi.fn(),
        messages,
        status: "ready",
        error: undefined,
        stop: vi.fn(),
        onSend: vi.fn(),
        onActionSend: vi.fn(),
        queuedMessages: [],
        isTurnSettling: false,
        isResolvingSession: false,
        isLoadingSession: false,
        isCreating: false,
        suppressOnboarding: true,
      } as unknown as ReturnType<typeof useExpertChatDrawer>);
      render(
        <ExpertChatDrawer
          target={{
            expertId: null,
            name: "Otto",
            role: "autopilot",
            avatarUrl: null,
          }}
          onClose={vi.fn()}
        />,
      );
    },
  },
  {
    name: "onboarding interview",
    host: "app/(no-navbar)/onboarding/steps/InterviewStep/components/InterviewChat.tsx",
    plainText: true,
    hidesFooters: true,
    // An interview shows question cards, and no other tool call.
    hidesCard: (type) =>
      type.startsWith("tool-") && type !== "tool-ask_question",
    // Otto's lookups read as one plain line each in the interview.
    ownCards: {
      "tool-web_fetch": /^Read |^Reading /,
      "tool-find_capability": /^Checked |^Checking your tools/,
    },
    mount: (messages) =>
      render(
        <InterviewChat
          draftKey="test-interview-draft"
          sessionId={SESSION_ID}
          isSendHeld={false}
          messages={messages}
          status="ready"
          error={undefined}
          queuedMessages={[]}
          isHydrating={false}
          isTurnSettling={false}
          isTurnRunning={false}
          isOver={false}
          meter={null}
          isDetailsPending={false}
          endsBeside={false}
          startOver={null}
          canFinishEarly={false}
          isLeaving={false}
          finishFailure={null}
          isNarrow={false}
          onSend={async () => {}}
          onStop={vi.fn()}
          onAskToFinish={vi.fn()}
          onFinish={async () => {}}
        />,
      ),
  },
];

/** Hosts that render the thread for an anonymous reader. They never show a
 *  live card, so they are out of the parity check on purpose. */
const READ_ONLY_HOSTS = ["app/(no-navbar)/share/chat/[token]/page.tsx"];

const KEPT_ATTRIBUTES = new Set([
  "role",
  "aria-label",
  "aria-checked",
  "aria-expanded",
  "aria-hidden",
  "aria-pressed",
  "aria-selected",
  "href",
  "type",
  "disabled",
  "name",
  "value",
  "alt",
  "placeholder",
  "src",
]);

/** What the reader gets from the thread: its elements, text, roles and
 *  controls, without styling or generated ids — a compact panel is allowed
 *  to look smaller, not to render something else. */
function threadSignature(onlyCardRow = false, withoutFooters = false): string {
  const logs = document.body.querySelectorAll('[role="log"]');
  expect(logs.length).toBe(1);
  const scope = onlyCardRow
    ? logs[0].querySelector(`[data-message-id="${CARD_ROW_ID}"]`)
    : logs[0];
  expect(scope).not.toBeNull();
  const clone = scope!.cloneNode(true) as Element;
  if (withoutFooters) {
    clone
      .querySelectorAll('[data-testid="turn-end-line"]')
      .forEach((footer) => footer.remove());
  }
  for (const element of [clone, ...clone.querySelectorAll("*")]) {
    for (const attribute of [...element.attributes]) {
      if (!KEPT_ATTRIBUTES.has(attribute.name))
        element.removeAttribute(attribute.name);
    }
  }
  return clone.outerHTML;
}

async function settle() {
  for (let i = 0; i < 3; i++) {
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
  }
}

function sourceFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    if (statSync(path).isDirectory())
      return name === "__tests__" ? [] : sourceFiles(path);
    return /\.tsx$/.test(name) && !/\.(test|stories)\.tsx$/.test(name)
      ? [path]
      : [];
  });
}

function filesRendering(tag: string): string[] {
  return sourceFiles(join(SRC, "app"))
    .filter((path) => readFileSync(path, "utf8").includes(`<${tag}`))
    .map((path) => relative(SRC, path).split(sep).join("/"))
    .sort();
}

class MockResizeObserver {
  observe() {}
  disconnect() {}
  unobserve() {}
}

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", MockResizeObserver);
  // Generated mocks answer with random data, which would differ from one
  // surface's render to the next. Nothing is waiting on review here.
  server.use(
    getGetV2GetPendingReviewsForChatSessionMockHandler([]),
    getGetV2GetPendingReviewsForExecutionMockHandler([]),
  );
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

// A message the server refuses comes back to the box that names its chat.
it.each([MAIN, ...OTHER_SURFACES])(
  "tells its message box which chat it writes to: $name",
  async ({ mount }) => {
    mount([]);
    const box = await screen.findByLabelText("Chat input");
    expect(box.dataset.session).toBe(SESSION_ID);
  },
);

// Each card mounts five full chat surfaces and the coverage checks read every
// source file under app/ — well past the 5s default on a loaded runner.
describe("chat surface parity", { timeout: 30_000 }, () => {
  it("covers every chat that renders the shared thread", () => {
    expect(filesRendering("ChatMessagesContainer")).toEqual(
      [MAIN, ...OTHER_SURFACES]
        .map((surface) => surface.host)
        .concat(READ_ONLY_HOSTS)
        .sort(),
    );
  });

  it("keeps a single message renderer, with no second copy of the card switch", () => {
    const renderer = "app/(platform)/copilot/components/ChatMessagesContainer/";
    for (const tag of ["MessagePartRenderer", "ChainMessageParts"]) {
      expect(
        filesRendering(tag).filter((path) => !path.startsWith(renderer)),
      ).toEqual([]);
    }
  });

  it("has a fixture for every card the main chat renders", () => {
    expect(
      MAIN_CHAT_CARD_TYPES.filter((type) => !(type in CARD_FIXTURES)),
    ).toEqual([]);
  });

  it.each(MAIN_CHAT_CARD_TYPES)(
    "renders %s on every other chat as the main chat does",
    async (type) => {
      const fixture = CARD_FIXTURES[type];
      expect(fixture, `no fixture for ${type}`).toBeDefined();
      const messages = transcriptFor(fixture);

      MAIN.mount(messages);
      await settle();
      const expected = threadSignature();
      const expectedCardRow = threadSignature(true);
      const expectedCardRowWithoutFooters = threadSignature(true, true);
      expect(
        document.body.querySelector('[role="log"]')?.textContent,
      ).toContain(fixture.marker);
      cleanup();

      for (const surface of OTHER_SURFACES) {
        surface.mount(messages);
        await settle();
        const ownLine = surface.ownCards?.[type];
        if (!ownLine && surface.hidesCard?.(type)) {
          const log = document.body.querySelector('[role="log"]');
          expect(
            log?.textContent ?? "",
            `${type} in the ${surface.name}`,
          ).not.toContain(fixture.marker);
          expect(log?.querySelector("a[href]") ?? null).toBeNull();
          cleanup();
          continue;
        }
        if (ownLine) {
          const log = document.body.querySelector('[role="log"]');
          const lines = [...(log?.querySelectorAll("p") ?? [])].map(
            (line) => line.textContent ?? "",
          );
          expect(
            lines.some((line) => ownLine.test(line)),
            `${type} in the ${surface.name}`,
          ).toBe(true);
          cleanup();
          continue;
        }
        expect(
          threadSignature(surface.plainText),
          `${type} in the ${surface.name}`,
        ).toBe(
          surface.plainText
            ? surface.hidesFooters
              ? expectedCardRowWithoutFooters
              : expectedCardRow
            : expected,
        );
        cleanup();
      }
    },
  );

  it.each([MAIN, ...OTHER_SURFACES].filter((surface) => !surface.hidesFooters))(
    "says in the $name why the server reads nothing aloud",
    async ({ mount }) => {
      voice.isOn = true;
      openCompany();
      onTestFinished(() => {
        voice.isOn = false;
        leaveCompany();
      });
      servePlan("canceled");
      mount(
        [
          { id: "u-1", role: "user", parts: [{ type: "text", text: "Who?" }] },
          {
            id: "a-1",
            role: "assistant",
            parts: [{ type: "text", text: "Call Northwind." }],
          },
        ],
        "org-acme",
      );

      await waitFor(() =>
        expect(
          screen
            .getByRole("button", { name: "Read aloud" })
            .closest('[data-testid="read-only-reason"]'),
        ).not.toBeNull(),
      );
    },
  );
});
