import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it } from "vitest";

import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME } from "@/tests/integrations/org-plan-status";
import { cleanup, render, screen } from "@/tests/integrations/test-utils";

import { PlanLine } from "../PlanLine";
import { useChatWork } from "../useChatWork";
import { servePlan } from "./serve-plan";

beforeEach(() =>
  useOrgTeamStore.setState({
    activeOrgID: ACME.id,
    orgs: [ACME],
    isLoaded: true,
  }),
);

afterEach(() => {
  cleanup();
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
});

function StartChat() {
  const { offReason } = useChatWork();
  return <button disabled={offReason !== null}>Start a chat</button>;
}

it.each([
  ["AutoGPT's models", 200, "Chats and workflows start", true],
  ["something that can't be read", 503, "Workflows start", false],
])(
  "without a plan, with chats on %s, the line and the button agree",
  async (_what, status, sentence, isOff) => {
    servePlan("none");
    if (status !== 200)
      server.use(
        http.get("*/api/chat/connections", () =>
          HttpResponse.json({ detail: "down" }, { status }),
        ),
      );
    render(
      <>
        <PlanLine />
        <StartChat />
      </>,
    );

    const line = await screen.findByRole("status");
    expect(line.textContent).toContain(`Acme has no plan yet. ${sentence}`);
    expect(screen.getByRole("button", { name: "Start a chat" })).toHaveProperty(
      "disabled",
      isOff,
    );
  },
);
