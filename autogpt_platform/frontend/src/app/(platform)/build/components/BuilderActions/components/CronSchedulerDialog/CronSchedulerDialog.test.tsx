import { getPostV1CreateExecutionScheduleResponseMock } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { GraphModel } from "@/app/api/__generated__/models/graphModel";
import { useGraphStore } from "@/app/(platform)/build/stores/graphStore";
import { server } from "@/mocks/mock-server";
import {
  ORG_HEADER_NAME,
  TEAM_HEADER_NAME,
} from "@/services/org-team/header-names";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { CronSchedulerDialog } from "./CronSchedulerDialog";

// happy-dom can't render Radix Dialog portals — mock the molecule so the open
// dialog's body renders inline.
function MockDialog({
  children,
  controlled,
}: {
  children: ReactNode;
  controlled?: { isOpen: boolean };
}) {
  if (controlled && !controlled.isOpen) return null;
  return <div role="dialog">{children}</div>;
}
function MockDialogContent({ children }: { children: ReactNode }) {
  return <>{children}</>;
}
MockDialog.Content = MockDialogContent;
vi.mock("@/components/molecules/Dialog/Dialog", () => ({ Dialog: MockDialog }));

// The inline dialog mounts the scheduler in the same commit as the hook's
// open effect, which resets the cron to the default one, so pass one.
function renderDialog(searchParams: string) {
  return render(
    <NuqsTestingAdapter searchParams={searchParams}>
      <CronSchedulerDialog
        open
        setOpen={vi.fn()}
        inputs={{}}
        credentials={{}}
        defaultCronExpression="0 9 * * *"
      />
    </NuqsTestingAdapter>,
  );
}

function team(id: string, name: string, isDefault = false) {
  return {
    id,
    name,
    slug: name.toLowerCase(),
    isDefault,
    joinPolicy: "OPEN" as const,
    orgId: "org-1",
  };
}

describe("CronSchedulerDialog team picker", () => {
  beforeEach(() => {
    // A team organization with teams, working in Growth, so the dialog would
    // offer a team choice unless it leaves it out.
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    useOrgTeamStore.setState({
      activeOrgID: "org-1",
      activeTeamID: "team-a",
      orgs: [
        {
          id: "org-1",
          name: "Acme",
          slug: "acme",
          avatarUrl: null,
          isPersonal: false,
          memberCount: 3,
        },
      ],
      teams: [
        team("team-home", "Acme", true),
        team("team-a", "Growth"),
        team("team-b", "Research"),
      ],
      isLoaded: true,
    });
  });

  afterEach(() => {
    delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
    window.localStorage.clear();
    useGraphStore.setState({ loadedGraph: null });
  });

  it("schedules a saved workflow in its own team, with no team choice", async () => {
    const sent: { org: string | null; team: string | null }[] = [];
    server.use(
      http.post("/api/proxy/api/graphs/:graphId/schedules", ({ request }) => {
        sent.push({
          org: request.headers.get(ORG_HEADER_NAME),
          team: request.headers.get(TEAM_HEADER_NAME),
        });
        return HttpResponse.json(
          getPostV1CreateExecutionScheduleResponseMock(),
        );
      }),
    );
    renderDialog(
      "?flowID=graph-xyz&flowVersion=2&organizationId=org-1&teamId=team-b",
    );

    expect(screen.getByRole("dialog")).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Change the team" }),
    ).toBeNull();
    expect(
      screen.getByText(
        "Your own schedule, kept with the workflows in Research.",
      ),
    ).toBeDefined();

    fireEvent.change(screen.getByLabelText("Schedule Name"), {
      target: { value: "Morning run" },
    });
    fireEvent.click(
      screen.getByRole("button", { name: "Schedule in Research" }),
    );

    await waitFor(() => {
      expect(sent).toEqual([{ org: "org-1", team: "team-b" }]);
    });
  });

  it("names the workflow's own team, and sends to it, whatever the address says", async () => {
    const sent: (string | null)[] = [];
    server.use(
      http.post("/api/proxy/api/graphs/:graphId/schedules", ({ request }) => {
        sent.push(request.headers.get(TEAM_HEADER_NAME));
        return HttpResponse.json(
          getPostV1CreateExecutionScheduleResponseMock(),
        );
      }),
    );
    useGraphStore.setState({
      loadedGraph: { id: "graph-xyz", team_id: "team-b" } as GraphModel,
    });
    renderDialog("?flowID=graph-xyz&organizationId=org-1&teamId=__org_home__");

    fireEvent.change(screen.getByLabelText("Schedule Name"), {
      target: { value: "Morning run" },
    });
    fireEvent.click(
      screen.getByRole("button", { name: "Schedule in Research" }),
    );
    await waitFor(() => expect(sent).toEqual(["team-b"]));
  });

  it("names the company for a company-wide workflow", () => {
    renderDialog("?flowID=graph-xyz&organizationId=org-1&teamId=__org_home__");

    expect(
      screen.getByRole("button", { name: "Schedule in Acme" }),
    ).toBeDefined();
    expect(
      screen.getByText("Your own schedule, kept with the workflows in Acme."),
    ).toBeDefined();
  });

  it("names no place in the person's own organization", () => {
    useOrgTeamStore.setState((state) => ({
      orgs: state.orgs.map((org) => ({ ...org, isPersonal: true })),
    }));
    renderDialog("?flowID=graph-xyz&organizationId=org-1&teamId=team-home");

    expect(screen.getByRole("button", { name: "Schedule" })).toBeDefined();
    expect(screen.queryByText(/^Your own schedule/)).toBeNull();
  });
});

describe("CronSchedulerDialog interval", () => {
  function captureSentCrons() {
    const sent: string[] = [];
    server.use(
      http.post(
        "/api/proxy/api/graphs/:graphId/schedules",
        async ({ request }) => {
          const body = (await request.json()) as { cron: string };
          sent.push(body.cron);
          return HttpResponse.json(
            getPostV1CreateExecutionScheduleResponseMock({ cron: body.cron }),
          );
        },
      ),
    );
    return sent;
  }

  it("keeps Done disabled while the interval is uneven", async () => {
    const user = userEvent.setup();
    const sent = captureSentCrons();
    renderDialog("?flowID=graph-xyz&flowVersion=2");
    const done = () => screen.getByRole("button", { name: "Schedule" });

    await waitFor(() => expect(done()).toHaveProperty("disabled", false));
    await user.click(screen.getByRole("combobox", { name: "Repeats" }));
    await user.click(await screen.findByRole("option", { name: "Custom" }));
    const field = screen.getByRole<HTMLInputElement>("spinbutton", {
      name: "Every",
    });
    await user.clear(field);
    await user.type(field, "45");

    expect(
      screen.getByText(
        "Use a number that divides 60, such as 10, 15, 20 or 30",
      ),
    ).toBeDefined();
    expect(done()).toHaveProperty("disabled", true);

    await user.clear(field);
    await user.type(field, "30");
    expect(done()).toHaveProperty("disabled", false);

    fireEvent.change(screen.getByLabelText("Schedule Name"), {
      target: { value: "Half-hourly run" },
    });
    await user.click(done());
    await waitFor(() => expect(sent).toEqual(["*/30 * * * *"]));
  });
});
