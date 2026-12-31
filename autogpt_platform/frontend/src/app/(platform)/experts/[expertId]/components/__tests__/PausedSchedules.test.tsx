import { useGetExpert } from "@/app/api/__generated__/endpoints/experts/experts";
import {
  getGetExpertMockHandler,
  getGetExpertResponseMock,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { useGetV1ListExecutionSchedulesForAUser } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { okData } from "@/app/api/helpers";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { expect, test } from "vitest";
import { getExpertSchedules } from "../../../helpers";
import { PausedSchedules } from "../PausedSchedules/PausedSchedules";
import { resumeErrorMessage } from "../PausedSchedules/helpers";

const morning: GraphExecutionJobInfo = {
  id: "morning",
  name: "Morning report",
  graph_id: "graph-1",
  graph_version: 1,
  user_id: "owner",
  expert_id: "expert-1",
  input_data: {},
  cron: "0 9 * * *",
  next_run_time: "",
  fingerprint: "morning-as-shown",
};
const running = { ...morning, next_run_time: "2099-01-01T09:00:00Z" };
const weekly = { ...morning, id: "weekly", name: "Weekly digest" };
const expert = getGetExpertResponseMock({
  id: "expert-1",
  name: "Ada",
  schedules_paused_at: null,
  workflows: [
    {
      id: "workflow-1",
      graph_id: morning.graph_id,
      library_agent_id: "library-1",
      store_listing_version_id: null,
      schedule_id: morning.id,
      name: "Report",
      description: null,
    },
  ],
});
const resumePath =
  "/api/proxy/api/experts/:expertId/schedules/:scheduleId/resume";

function ScheduleList() {
  const { data } = useGetV1ListExecutionSchedulesForAUser();
  return <PausedSchedules expert={expert} schedules={okData(data) ?? []} />;
}

test("same-name schedules show their cadence and timezone in words", () => {
  const evening = {
    ...morning,
    id: "evening",
    cron: "0 18 * * *",
    timezone: "Europe/Paris",
  };
  render(<PausedSchedules expert={expert} schedules={[morning, evening]} />);
  for (const label of [
    "Morning report (Every day at 09:00, UTC)",
    "Morning report (Every day at 18:00, Europe/Paris)",
  ]) {
    expect(screen.getByText(label)).not.toBeNull();
    expect(
      screen.getByRole("button", { name: `Resume ${label}` }),
    ).not.toBeNull();
  }
});

test("identical labels and cadences are numbered, never shown by id", () => {
  const other = { ...morning, id: "second", input_data: { channel: "other" } };
  render(<PausedSchedules expert={expert} schedules={[morning, other]} />);
  for (const ordinal of [1, 2]) {
    const label = `Morning report (Every day at 09:00, UTC) #${ordinal}`;
    expect(screen.getByText(label)).not.toBeNull();
    expect(
      screen.getByRole("button", { name: `Resume ${label}` }),
    ).not.toBeNull();
  }
  expect(screen.queryByText(/second/)).toBeNull();
});

test("the panel says why the schedules are paused and what resuming costs", () => {
  render(<PausedSchedules expert={expert} schedules={[morning]} />);
  const note = screen.getByText(/These workflows won't run until you resume/);
  // The expert's page names the expert, never Otto.
  expect(note.textContent).not.toMatch(/Otto/);
  expect(note.textContent).toContain(`when ${expert.name} was fired`);
  expect(note.textContent).toMatch(/You paused them/);
  expect(note.textContent).toMatch(/spends credits/);
  expect(note.textContent).not.toMatch(/\b(agent|graph)s?\b/i);
  // Short sentences, not one run-on line.
  for (const sentence of note.textContent!.split(/(?<=\.)\s+/)) {
    expect(sentence.split(" ").length).toBeLessThanOrEqual(16);
  }
});

test("the panel falls back to this expert when the expert has no name", () => {
  render(
    <PausedSchedules
      expert={{ ...expert, name: "  " }}
      schedules={[morning]}
    />,
  );
  const note = screen.getByText(/These workflows won't run until you resume/);
  expect(note.textContent).toContain("when this expert was fired");
  expect(note.textContent).not.toMatch(/Otto/);
});

test("deliberately paused schedules are listed calmly, not as a warning", () => {
  render(<PausedSchedules expert={expert} schedules={[morning]} />);
  expect(screen.queryByRole("alert")).toBeNull();
  expect(
    screen.getByRole("heading", { name: "Paused schedules" }),
  ).toBeDefined();
});

test("a typed name cannot shadow a generated schedule label", () => {
  const duplicate = { ...morning, id: "second" };
  const collision = {
    ...morning,
    id: "third",
    name: "Morning report (Every day at 09:00, UTC) #1",
  };
  render(
    <PausedSchedules
      expert={expert}
      schedules={[morning, duplicate, collision]}
    />,
  );
  const buttons = screen.getAllByRole("button", { name: /^Resume / });
  expect(buttons).toHaveLength(3);
  expect(new Set(buttons.map((b) => b.getAttribute("aria-label"))).size).toBe(
    3,
  );
});

test("legacy installation links do not override another expert's attribution", () => {
  const legacy = { ...morning, expert_id: null };
  const reassigned = { ...morning, expert_id: "another-expert" };
  expect(getExpertSchedules(expert, [legacy, reassigned, weekly])).toEqual([
    legacy,
    weekly,
  ]);
});

test("only paused recurring workflows get a resume action", () => {
  const { rerender } = render(
    <PausedSchedules expert={expert} schedules={[]} />,
  );
  expect(screen.queryByRole("list")).toBeNull();
  rerender(
    <PausedSchedules
      expert={expert}
      schedules={[
        running,
        { ...weekly, cron: "" },
        { ...morning, expert_id: null },
        { ...morning, expert_id: "someone-else" },
        { ...weekly, graph_id: "removed" },
        // Not one the listing marked as resumable.
        { ...weekly, fingerprint: null },
      ]}
    />,
  );
  expect(screen.queryByRole("list")).toBeNull();
});

test("resuming a named schedule refreshes the list and leaves the other one paused", async () => {
  const user = userEvent.setup();
  const requests: { path: string; query: string; body: unknown }[] = [];
  server.use(
    getGetV1ListExecutionSchedulesForAUserMockHandler([morning, weekly]),
    http.post(resumePath, async ({ params, request }) => {
      // Recorded here and checked after the click: a failed expect in a
      // handler only surfaces as a 500 and a timed-out wait.
      requests.push({
        path: `${params.expertId}/${params.scheduleId}`,
        query: new URL(request.url).search,
        body: await request.json(),
      });
      server.use(
        getGetV1ListExecutionSchedulesForAUserMockHandler([running, weekly]),
      );
      return new HttpResponse(null, { status: 204 });
    }),
  );
  render(<ScheduleList />);
  const button = await screen.findByRole("button", {
    name: "Resume Morning report",
  });
  expect(screen.getByText("Weekly digest")).toBeDefined();
  expect(requests).toEqual([]);
  await user.click(button);
  await waitFor(() => expect(screen.queryByText("Morning report")).toBeNull());
  expect(requests).toEqual([
    {
      path: "expert-1/morning",
      query: "",
      // The installation and the fingerprint it was shown, never the
      // configuration.
      body: { workflow_id: "workflow-1", fingerprint: "morning-as-shown" },
    },
  ]);
  expect(
    await screen.findByRole("button", { name: "Resume Weekly digest" }),
  ).toBeDefined();
});

test("a schedule resumes through the installation that records it", async () => {
  const user = userEvent.setup();
  const workflows = [
    { ...expert.workflows[0], id: "workflow-0", schedule_id: "elsewhere" },
    ...expert.workflows,
  ];
  const sent: unknown[] = [];
  server.use(
    http.post(resumePath, async ({ request }) => {
      sent.push(
        ((await request.json()) as { workflow_id: string }).workflow_id,
      );
      return new HttpResponse(null, { status: 204 });
    }),
  );
  render(
    <PausedSchedules
      expert={{ ...expert, workflows }}
      schedules={[{ ...morning, removal_pending: true }]}
    />,
  );
  await user.click(
    screen.getByRole("button", { name: "Resume Morning report" }),
  );
  await waitFor(() => expect(sent).toEqual(["workflow-1"]));
});

test("a stopped install-time job with no installation gets no resume action", () => {
  const retired = { ...morning, id: "retired", removal_pending: true };
  render(<PausedSchedules expert={expert} schedules={[retired]} />);
  expect(screen.queryByRole("list")).toBeNull();
});

function ExpertSchedules() {
  const { data } = useGetExpert(expert.id);
  const current = okData(data);
  if (!current || current.schedules_paused_at) return null;
  return <PausedSchedules expert={current} schedules={[morning]} />;
}

test("a concurrent budget pause replaces the stale resume action", async () => {
  const user = userEvent.setup();
  server.use(
    getGetExpertMockHandler(expert),
    http.post(resumePath, () => {
      server.use(
        getGetExpertMockHandler({
          ...expert,
          schedules_paused_at: new Date("2026-05-01T09:00:00Z"),
        }),
      );
      return HttpResponse.json({ detail: "Schedules paused" }, { status: 409 });
    }),
  );
  render(<ExpertSchedules />);
  await user.click(
    await screen.findByRole("button", { name: "Resume Morning report" }),
  );
  await waitFor(() => expect(screen.queryByRole("list")).toBeNull());
});

test("a failed resume keeps the choice available for a retry", async () => {
  const user = userEvent.setup();
  let attempts = 0;
  server.use(
    http.post(resumePath, () => {
      attempts++;
      return HttpResponse.json({ detail: "Try again" }, { status: 503 });
    }),
  );
  render(
    <>
      <PausedSchedules expert={expert} schedules={[morning]} />
      <Toaster />
    </>,
  );
  const button = screen.getByRole("button", { name: "Resume Morning report" });
  await user.click(button);
  expect(
    await screen.findByText("Could not resume Morning report"),
  ).toBeDefined();
  await waitFor(() => {
    expect(attempts).toBe(1);
    expect(button).toHaveProperty("disabled", false);
  });
  await user.click(button);
  await waitFor(() => expect(attempts).toBe(2));
});

test("a successful resume announces the schedule by name", async () => {
  const user = userEvent.setup();
  server.use(
    http.post(resumePath, () => new HttpResponse(null, { status: 204 })),
  );
  render(
    <>
      <PausedSchedules expert={expert} schedules={[morning]} />
      <Toaster />
    </>,
  );
  await user.click(
    screen.getByRole("button", { name: "Resume Morning report" }),
  );
  expect(await screen.findByText("Resumed Morning report")).toBeDefined();
  expect(screen.queryByText("Could not resume Morning report")).toBeNull();
});

test("a failed resume says why by its status", () => {
  const failure = (status: number) => new ApiError("failed", status, {});
  expect(resumeErrorMessage(failure(404))).toMatch(/changed or removed/);
  expect(resumeErrorMessage(failure(409))).toMatch(/paused or being changed/);
  expect(resumeErrorMessage(failure(402))).toMatch(/plan/);
  expect(resumeErrorMessage(failure(503))).toBe("Please try again.");
  expect(resumeErrorMessage(new Error("offline"))).toBe("Please try again.");
});
