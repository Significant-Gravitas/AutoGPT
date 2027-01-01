import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import {
  getListCopilotSharedFilesMockHandler,
  getListCopilotSkillsMockHandler200,
} from "@/app/api/__generated__/endpoints/skills/skills.msw";
import {
  servePlan,
  STOPPED,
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

it.each(STOPPED)(
  "makes, uploads and publishes nothing, and still reads and deletes (%s)",
  async (state) => {
    servePlan(state);
    render(<SkillsPanel onGuidedPrompt={vi.fn()} />);

    const line = await screen.findByText(/^Acme('s plan| has no plan)/);
    expect(line.textContent).toContain(
      state === "ended" ? "It's read-only" : "Skills can be added, changed",
    );
    await screen.findByText("weekly-report");
    expect(whatIsOff()).toEqual(OFF);
  },
);

it("makes one in a chat on the person's own AI connection", async () => {
  servePlan("none", { hasOwnConnection: true });
  render(<SkillsPanel onGuidedPrompt={vi.fn()} />);

  await screen.findByText("weekly-report");
  await vi.waitFor(() =>
    expect(whatIsOff()).toEqual(OFF.filter((name) => name !== "New skill")),
  );
});

it("switches nothing off while the plan runs", async () => {
  servePlan("active");
  render(<SkillsPanel onGuidedPrompt={vi.fn()} />);
  await screen.findByText("weekly-report");
  expect(whatIsOff()).toEqual([]);
});
