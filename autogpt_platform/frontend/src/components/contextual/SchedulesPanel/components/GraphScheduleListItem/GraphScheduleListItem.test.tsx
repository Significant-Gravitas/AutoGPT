import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { QueryClient } from "@tanstack/react-query";
import { afterEach, describe, expect, it } from "vitest";
import {
  servePlan,
  STOPPED,
  untilPlanDrawn,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { GraphScheduleListItem } from "./GraphScheduleListItem";

const schedule: GraphExecutionJobInfo = {
  id: "schedule",
  user_id: "owner",
  name: "Expert schedule",
  graph_id: "graph",
  graph_version: 1,
  cron: "0 9 * * *",
  input_data: {},
  next_run_time: "",
};

describe("GraphScheduleListItem", () => {
  afterEach(leaveCompany);

  it.each(STOPPED)(
    "promises no run while the plan is %s, in the row and in the dialog",
    async (state) => {
      openCompany();
      servePlan(state);
      render(
        <GraphScheduleListItem
          schedule={{
            ...schedule,
            organization_id: "org-acme",
            next_run_time: new Date(Date.now() + 3_600_000).toISOString(),
          }}
        />,
      );

      const paused =
        state === "ended"
          ? "Paused until the plan is renewed"
          : "Paused until Acme has a plan";
      expect((await screen.findByText(paused)).title).toBe("");
      await userEvent.setup().click(screen.getByLabelText("View schedule"));
      await screen.findByText("Next run");
      expect(screen.getAllByText(paused)).toHaveLength(2);
      expect(screen.queryByText(/in about 1 hour/)).toBeNull();
    },
  );

  it("leaves one paused by itself as it is: a plan wouldn't start it", async () => {
    openCompany();
    const asked = servePlan("ended");
    const queryClient = new QueryClient();
    render(
      <GraphScheduleListItem
        schedule={{ ...schedule, organization_id: "org-acme" }}
      />,
      { queryClient },
    );
    await untilPlanDrawn(asked, queryClient);
    expect(screen.getByText("Paused")).toBeDefined();
  });

  it("shows a paused schedule with its name and actions", () => {
    render(<GraphScheduleListItem schedule={schedule} />);
    expect(screen.getByText("Expert schedule")).toBeDefined();
    expect(screen.getByText("Paused").title).toBe(
      "Ask Otto to resume this schedule in chat.",
    );
    expect(screen.queryByText("Pending")).toBeNull();
  });

  it("does not suggest resuming a finished one-time schedule", async () => {
    render(
      <GraphScheduleListItem
        schedule={{ ...schedule, cron: "", next_run_time: "" }}
      />,
    );
    await userEvent.setup().click(screen.getByLabelText("View schedule"));
    expect(await screen.findByText("Next run")).toBeDefined();
    expect(
      screen.queryAllByTitle("Ask Otto to resume this schedule in chat."),
    ).toHaveLength(0);
  });

  it("shows the relative next run in both the row and the dialog", async () => {
    // The other side of nextRunValue: a schedule that is actually going to
    // fire. The row prefixes it, the dialog shows it bare, and neither says
    // Paused.
    const future = new Date(Date.now() + 60 * 60 * 1000).toISOString();
    render(
      <GraphScheduleListItem
        schedule={{ ...schedule, next_run_time: future }}
      />,
    );
    expect(screen.getByText(/^Next in about 1 hour$/).title).toBe(
      new Date(future).toString(),
    );
    expect(screen.queryByText("Paused")).toBeNull();

    await userEvent.setup().click(screen.getByLabelText("View schedule"));
    expect(await screen.findByText("Next run")).toBeDefined();
    expect(screen.getByText("in about 1 hour")).toBeDefined();
  });

  it("says Paused in the View dialog too, not Pending", async () => {
    // The row and the dialog used to derive this separately, so a paused
    // schedule read "Paused" in the row and "Next run: Pending" on opening it.
    render(<GraphScheduleListItem schedule={schedule} />);
    await userEvent.setup().click(screen.getByLabelText("View schedule"));

    expect(await screen.findByText("Next run")).toBeDefined();
    expect(screen.queryByText("Pending")).toBeNull();
    expect(screen.getAllByText("Paused").length).toBeGreaterThan(1);
    expect(
      screen.getAllByTitle("Ask Otto to resume this schedule in chat."),
    ).toHaveLength(2);
  });
});
