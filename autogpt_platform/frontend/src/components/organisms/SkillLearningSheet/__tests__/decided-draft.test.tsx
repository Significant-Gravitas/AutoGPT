import {
  getDecideSkillLearningProposalMockHandler200,
  getGetSkillLearningDetailMockHandler200,
} from "@/app/api/__generated__/endpoints/skill-learning/skill-learning.msw";
import type { SkillVersionSummary } from "@/app/api/__generated__/models/skillVersionSummary";
import { server } from "@/mocks/mock-server";
import { act, renderHook, waitFor } from "@/tests/integrations/test-utils";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { expect, it } from "vitest";
import { useSkillLearningSheet } from "../useSkillLearningSheet";
import { useSkillReviewState } from "../useSkillReviewState";

const SKILL = "csv-import-checks";
const USE = {
  version_id: "ver-9",
  loads: 0,
  checks_passed: 0,
  checks_failed: 0,
  reported_working: 0,
  reported_failed: 0,
  stopped_mid_use: 0,
  unknown: 0,
  reuse_label: "Not yet reused",
};
const PROPOSAL: SkillVersionSummary = {
  id: "ver-9",
  skill_name: SKILL,
  expert_id: null,
  version: 9,
  origin: "saved_overnight",
  origin_label: "Saved overnight",
  summary: "Added a duplicate column check",
  state: "needs_decision",
  state_label: "Needs your decision",
  state_reason: "",
  created_at: new Date("2026-09-14T03:00:00Z"),
  description: "Import a CSV",
  triggers: [],
  body: "1. Reject duplicate columns\n",
  evidence: [],
  limits: [],
  sources: [],
  use: USE,
  base_version_id: null,
  restored_from_version_id: null,
  blocked_pattern_class: null,
  blocked_step: null,
};

// The drawer's tab changes in the same moment a decision comes through. What the
// drawer does about the decision then waits behind that change, and runs once
// React gets to both.
function useDrawer() {
  const { state, update } = useSkillReviewState(null, SKILL, null);
  return useSkillLearningSheet({
    expertId: null,
    skillName: SKILL,
    state,
    update,
    onChanged: () => update({ view: "history" }),
  });
}

it.each(["keep_current", "apply", "apply_edited"] as const)(
  "clears the text that stood there when another change is waiting as it is decided: %s",
  async (action) => {
    server.use(
      getGetSkillLearningDetailMockHandler200({
        skill_name: SKILL,
        expert_id: null,
        state: "needs_decision",
        state_label: "Needs your decision",
        current_version: null,
        open_decision: PROPOSAL,
        versions: [PROPOSAL],
        policy: {},
        use: USE,
      }),
      getDecideSkillLearningProposalMockHandler200({
        status: "applied",
        status_label: "Applied",
        reason: "",
        version: null,
        pattern_class: null,
        blocked_step: null,
      }),
    );
    const queryClient = new QueryClient();
    const { result } = renderHook(useDrawer, {
      wrapper: ({ children }: { children: ReactNode }) => (
        <QueryClientProvider client={queryClient}>
          {children}
        </QueryClientProvider>
      ),
    });
    await waitFor(() => expect(result.current.detail).not.toBeNull());
    act(() => result.current.setDecisionDraft("Mine"));
    expect(result.current.decisionDraft).toBe("Mine");

    act(() => result.current.decideProposal("ver-9", action));

    await waitFor(() => expect(result.current.view).toBe("history"));
    expect(result.current.decisionDraft).toBe("");
  },
);
