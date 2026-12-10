import { getGetV2GetSpecificBlocksMockHandler } from "@/app/api/__generated__/endpoints/default/default.msw";
import {
  getGetV1GetExecutionDetailsMockHandler,
  getGetV1ListGraphExecutionsMockHandler,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2GetLibraryAgentMockHandler,
  getGetV2GetLibraryAgentResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV2ListPresetsMockHandler } from "@/app/api/__generated__/endpoints/presets/presets.msw";
import { getGetV1ListExecutionSchedulesForAGraphMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { AgentExecutionStatus } from "@/app/api/__generated__/models/agentExecutionStatus";
import type { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import { server } from "@/mocks/mock-server";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import AgentLibraryPage from "../page";

// Below the lg breakpoint (1024 px) a dialog opens as a drawer. Opened from
// the keyboard, it has to take focus as the modal above lg does, or Tab walks
// the page hidden behind it (#17607).

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "library-agent" }),
  usePathname: () => "/library/agents/library-agent",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-1", email: "u@example.com" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: () => false,
  useFlagStatus: () => ({ enabled: false, ready: true }),
}));

const GRAPH_ID = "graph-1";
const PHONE_WIDTH = 390;
const DESKTOP_WIDTH = 1440;

const run: GraphExecutionMeta = {
  id: "run-a",
  user_id: "user-1",
  graph_id: GRAPH_ID,
  graph_version: 1,
  inputs: {},
  credential_inputs: {},
  nodes_input_masks: {},
  preset_id: null,
  status: AgentExecutionStatus.COMPLETED,
  started_at: new Date(),
  ended_at: new Date(),
  stats: { node_exec_count: 1, node_error_count: 0 },
};

beforeEach(() => {
  server.use(
    getGetV2GetLibraryAgentMockHandler(
      getGetV2GetLibraryAgentResponseMock({
        id: "library-agent",
        graph_id: GRAPH_ID,
        graph_version: 1,
        name: "Inbox digest",
        input_schema: { type: "object", properties: {} },
        credentials_input_schema: { type: "object", properties: {} },
        has_external_trigger: false,
        trigger_setup_info: null,
        has_sensitive_action: false,
        has_human_in_the_loop: false,
        recommended_schedule_cron: null,
      }),
    ),
    getGetV1ListGraphExecutionsMockHandler(() => ({
      executions: [run],
      pagination: {
        total_items: 1,
        total_pages: 1,
        current_page: 1,
        page_size: 20,
      },
    })),
    getGetV1GetExecutionDetailsMockHandler(() => ({
      ...run,
      inputs: {},
      outputs: { result: ["Output of run-a"] },
      node_executions: [],
    })),
    getGetV1ListExecutionSchedulesForAGraphMockHandler([]),
    getGetV2ListPresetsMockHandler({
      presets: [],
      pagination: {
        total_items: 0,
        total_pages: 0,
        current_page: 1,
        page_size: 100,
      },
    }),
    getGetV2GetSpecificBlocksMockHandler([]),
  );
});

const innerWidthDescriptor = Object.getOwnPropertyDescriptor(
  window,
  "innerWidth",
);

function setWindowWidth(width: number) {
  act(() => {
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      value: width,
    });
    window.dispatchEvent(new Event("resize"));
  });
}

afterEach(() => {
  act(() => {
    if (innerWidthDescriptor) {
      Object.defineProperty(window, "innerWidth", innerWidthDescriptor);
    } else {
      Reflect.deleteProperty(window, "innerWidth");
    }
    window.dispatchEvent(new Event("resize"));
  });
});

async function renderWithRunSelected(width: number) {
  setWindowWidth(width);
  const user = userEvent.setup();
  render(
    <NuqsTestingAdapter
      hasMemory
      searchParams="activeTab=runs&activeItem=run-a"
    >
      <AgentLibraryPage />
    </NuqsTestingAdapter>,
  );
  expect(await screen.findByText("Output of run-a")).toBeDefined();
  return user;
}

// Radix gives focus back on the task after the dialog's content has gone. A
// drawer's content waits for its closing slide, which happy-dom never runs,
// so end it as a browser would.
async function waitUntilClosed(name: string) {
  const drawer = document.querySelector<HTMLElement>("[data-vaul-drawer]");
  if (drawer) {
    await waitFor(() =>
      expect(drawer.getAttribute("data-state")).toBe("closed"),
    );
    const { animationName } = getComputedStyle(drawer);
    act(() => {
      drawer.dispatchEvent(
        new AnimationEvent("animationend", { animationName }),
      );
    });
  }
  await waitFor(() =>
    expect(screen.queryByRole("dialog", { name, hidden: true })).toBeNull(),
  );
  await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
}

test.each([
  ["a phone, as a drawer", PHONE_WIDTH, true],
  ["a desktop, as a modal", DESKTOP_WIDTH, false],
])(
  "on %s, the share dialog opened from the keyboard takes focus, keeps Tab inside it and gives focus back on Escape",
  async (_, width, isDrawer) => {
    const user = await renderWithRunSelected(width);
    const share = screen.getByRole("button", { name: "Share results" });
    act(() => share.focus());

    await user.keyboard("{Enter}");

    const dialog = await screen.findByRole("dialog", {
      name: "Share Workflow Run",
    });
    expect(dialog.hasAttribute("data-vaul-drawer")).toBe(isDrawer);
    const close = within(dialog).getByRole("button", { name: "Close" });
    const enableSharing = within(dialog).getByRole("button", {
      name: "Enable Sharing",
    });
    await waitFor(() => expect(document.activeElement).toBe(close));

    await user.tab();
    expect(document.activeElement).toBe(enableSharing);
    await user.tab();
    expect(document.activeElement).toBe(close);
    await user.tab({ shift: true });
    expect(document.activeElement).toBe(enableSharing);

    await user.keyboard("{Escape}");
    await waitUntilClosed("Share Workflow Run");

    expect(document.activeElement).toBe(share);
  },
);
