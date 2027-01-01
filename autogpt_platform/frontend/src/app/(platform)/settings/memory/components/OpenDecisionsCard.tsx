"use client";

import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { DecisionRequestAction } from "@/app/api/__generated__/models/decisionRequestAction";
import type { Expert } from "@/app/api/__generated__/models/expert";
import type { SkillVersionSummary } from "@/app/api/__generated__/models/skillVersionSummary";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { skillDetailHref } from "@/services/skill-learning/helpers";
import Link from "next/link";

interface Props {
  decisions: SkillVersionSummary[];
  experts: Expert[];
  isDeciding: boolean;
  onDecide: (
    proposal: SkillVersionSummary,
    action: DecisionRequestAction,
  ) => void;
  onOpen: (proposal: SkillVersionSummary) => void;
}

export function OpenDecisionsCard({
  decisions,
  experts,
  isDeciding,
  onDecide,
  onOpen,
}: Props) {
  const { offReason } = useOrgWork();
  if (decisions.length === 0) return null;
  return (
    <div
      className="flex flex-col rounded-large border border-warning-border bg-warning-surface/40 px-4 py-4 shadow-message-table"
      data-testid="open-decisions-card"
    >
      <Text variant="body" weight="medium" as="span">
        Needs your decision
      </Text>
      <Text variant="small" as="span" tone="muted">
        Proposed changes to skills you control. Unrelated learning continues.
      </Text>
      <ul className="mt-2 flex flex-col divide-y divide-warning/20">
        {decisions.map((proposal) => (
          <li
            key={proposal.id}
            className="flex flex-col gap-2 py-3 sm:flex-row sm:items-center sm:justify-between"
          >
            <div className="min-w-0">
              <Text variant="small" weight="medium" as="span">
                {proposal.expert_id ? (
                  <Link
                    href={skillDetailHref({
                      expertId: proposal.expert_id,
                      skillName: proposal.skill_name,
                      versionId: proposal.id,
                    })}
                    className="underline-offset-2 hover:underline"
                  >
                    {proposal.skill_name}
                  </Link>
                ) : (
                  // Otto's own skills are read on this page.
                  <button
                    type="button"
                    className="underline-offset-2 hover:underline"
                    onClick={() => onOpen(proposal)}
                  >
                    {proposal.skill_name}
                  </button>
                )}
                {" · "}
                {experts.find((expert) => expert.id === proposal.expert_id)
                  ?.name ?? "Otto"}
              </Text>
              <Text variant="small" as="p" tone="secondary">
                {proposal.summary || proposal.description} —{" "}
                {proposal.state_reason}
              </Text>
            </div>
            <div className="flex shrink-0 gap-2">
              <Button
                variant="secondary"
                size="small"
                disabled={isDeciding}
                onClick={() => onDecide(proposal, "keep_current")}
              >
                Keep current
              </Button>
              <WorkButton
                offReason={offReason}
                variant="primary"
                size="small"
                disabled={isDeciding}
                onClick={() => onDecide(proposal, "apply")}
              >
                Apply change
              </WorkButton>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
