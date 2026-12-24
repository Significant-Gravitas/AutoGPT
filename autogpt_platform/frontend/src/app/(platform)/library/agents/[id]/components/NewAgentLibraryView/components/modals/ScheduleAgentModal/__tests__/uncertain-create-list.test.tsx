import {
  getListCopilotFollowupSchedulesMockHandler,
  getListPausedScheduledChatsMockHandler,
} from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { SchedulesPanel } from "@/components/contextual/SchedulesPanel/SchedulesPanel";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { act, render, screen } from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, expect, test, vi } from "vitest";
import { ScheduleAgentModal } from "../ScheduleAgentModal";

const PERSONAL = "org-personal";
const ACME = "org-acme";
const OTHER = "org-other";
const NO_ANSWER = 0;

function makeSchedule(name: string): GraphExecutionJobInfo {
  return {
    id: name,
    name,
    user_id: "user-1",
    graph_id: "graph-xyz",
    graph_version: 1,
    agent_name: name,
    cron: "0 9 * * *",
    input_data: {},
    next_run_time: "2030-01-01T09:00:00Z",
    kind: "graph",
    timezone: "UTC",
  };
}

// Lists each organization's schedules apart, as the backend does; a request
// that names none is for the person's own. A create is stored, then its
// answer is lost or fails.
function serveSchedules(createStatus: number) {
  const byOrg = new Map(
    [PERSONAL, ACME, OTHER].map((org) => [org, [makeSchedule(`${org} daily`)]]),
  );
  function schedulesFor(request: Request) {
    return byOrg.get(request.headers.get("X-Org-Id") || PERSONAL)!;
  }
  server.use(
    http.get("/api/proxy/api/schedules", ({ request }) =>
      HttpResponse.json(schedulesFor(request)),
    ),
    getListCopilotFollowupSchedulesMockHandler([]),
    getListPausedScheduledChatsMockHandler([]),
    http.post(
      "/api/proxy/api/graphs/:graphId/schedules",
      async ({ request }) => {
        const { name } = (await request.json()) as { name: string };
        schedulesFor(request).push(makeSchedule(name));
        return createStatus === NO_ANSWER
          ? HttpResponse.error()
          : HttpResponse.json({ detail: "Failed" }, { status: createStatus });
      },
    ),
  );
}

function openOrganization(id: string) {
  act(() =>
    useOrgTeamStore.setState({
      activeOrgID: id,
      activeTeamID: null,
      isLoaded: true,
    }),
  );
}

// The app's client keeps a fetched list for a minute; the tests' default
// client would fetch it again on every mount and hide a stale one.
function makeQueryClient() {
  return new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
  });
}

afterEach(() => {
  window.sessionStorage.clear();
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
});

test.each([
  {
    workflow: "a team organization's workflow",
    organizationID: ACME,
    open: ACME,
    status: 503,
  },
  {
    workflow: "a personal workflow",
    organizationID: PERSONAL,
    open: PERSONAL,
    status: NO_ANSWER,
  },
  {
    workflow: "a workflow from before organizations",
    organizationID: null,
    open: PERSONAL,
    status: 409,
  },
])(
  "after an uncertain create for $workflow, the list the toast points to shows it, in that workspace only",
  async ({ organizationID, open, status }) => {
    serveSchedules(status);
    const user = userEvent.setup();
    const queryClient = makeQueryClient();
    const schedules = <SchedulesPanel onGuidedPrompt={vi.fn()} />;

    openOrganization(OTHER);
    const list = render(schedules, { queryClient });
    expect(await screen.findByText(`${OTHER} daily`)).toBeDefined();
    openOrganization(open);
    expect(await screen.findByText(`${open} daily`)).toBeDefined();
    list.unmount();

    const modal = render(
      <>
        <ScheduleAgentModal
          isOpen
          onClose={vi.fn()}
          agent={
            {
              id: "lib-1",
              graph_id: "graph-xyz",
              graph_version: 1,
              name: "Digest",
              recommended_schedule_cron: null,
              organization_id: organizationID,
              team_id: null,
            } as LibraryAgent
          }
          inputValues={{}}
          inputCredentials={{}}
        />
        <Toaster />
      </>,
      { queryClient },
    );
    await user.click(await screen.findByRole("button", { name: "Schedule" }));
    expect(
      await screen.findByRole("link", { name: "View schedules" }),
    ).toBeDefined();
    modal.unmount();

    render(schedules, { queryClient });
    expect(await screen.findByText("Run Digest")).toBeDefined();
    expect(screen.getByText(`${open} daily`)).toBeDefined();

    openOrganization(OTHER);
    expect(await screen.findByText(`${OTHER} daily`)).toBeDefined();
    expect(screen.queryByText("Run Digest")).toBeNull();
  },
);
