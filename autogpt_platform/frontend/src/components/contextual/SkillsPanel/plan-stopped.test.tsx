import { QueryClient } from "@tanstack/react-query";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import {
  getListCopilotSharedFilesMockHandler,
  getListCopilotSkillsMockHandler200,
} from "@/app/api/__generated__/endpoints/skills/skills.msw";
import {
  servePlan,
  STOPPED,
  untilPlanDrawn,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { whatIsOff } from "@/app/(platform)/components/PlanLine/__tests__/what-is-off";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import { render, screen } from "@/tests/integrations/test-utils";

import { SkillsPanel } from "./SkillsPanel";

const OFF = [
  "Upload skill",
  "New skill",
  "Publish skill to marketplace",
  "Add files",
  "Add folder",
];

beforeEach(() => {
  openCompany();
  server.use(
    getGetV2ListOrganizationMembersMockHandler([]),
    getListCopilotSkillsMockHandler200([
      { name: "weekly-report", description: "How Friday's report is made." },
    ]),
    getListCopilotSharedFilesMockHandler([]),
  );
});

afterEach(leaveCompany);

async function open(...plan: Parameters<typeof servePlan>) {
  const queryClient = new QueryClient();
  const asked = servePlan(...plan);
  render(<SkillsPanel onGuidedPrompt={vi.fn()} />, { queryClient });
  await screen.findByText("weekly-report");
  await untilPlanDrawn(asked, queryClient);
}

it.each(STOPPED)(
  "makes, uploads and publishes nothing, and still reads and deletes (%s)",
  async (state) => {
    await open(state);
    expect(
      screen.getByText(/^Acme('s plan| has no plan)/).textContent,
    ).toContain(
      state === "ended" ? "It's read-only" : "Skills can be added, changed",
    );
    expect(whatIsOff()).toEqual(OFF);
  },
);

it("says so in the dialog of a chat too", async () => {
  const queryClient = new QueryClient();
  const asked = servePlan("none");
  render(<SkillsPanel onGuidedPrompt={vi.fn()} withHeading={false} />, {
    queryClient,
  });
  await screen.findByText("weekly-report");
  await untilPlanDrawn(asked, queryClient);
  expect(
    screen.getAllByText(/^Acme has no plan yet\. Skills can be added/),
  ).toHaveLength(1);
});

it("makes one in a chat on the person's own AI connection", async () => {
  await open("none", { hasOwnConnection: true });
  expect(whatIsOff()).toEqual(OFF.filter((name) => name !== "New skill"));
});

it("switches nothing off while the plan runs", async () => {
  await open("active");
  expect(whatIsOff()).toEqual([]);
  expect(screen.queryByText(/^Acme/)).toBeNull();
});
