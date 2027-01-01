"use client";

import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { DecisionRequestAction } from "@/app/api/__generated__/models/decisionRequestAction";
import { SkillVersionSummary } from "@/app/api/__generated__/models/skillVersionSummary";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import {
  stepChanges,
  stripFrontmatter,
} from "@/services/skill-learning/helpers";
import { PackageFiles } from "./PackageFiles/PackageFiles";

interface Props {
  proposal: SkillVersionSummary;
  current: SkillVersionSummary | null;
  draft: string;
  hasPreviousDraft: boolean;
  onRecoverDraft: () => void;
  isBusy: boolean;
  onDraftChange: (value: string) => void;
  onDecide: (versionId: string, action: DecisionRequestAction) => void;
}

export function DecisionView({
  proposal,
  current,
  draft,
  hasPreviousDraft,
  onRecoverDraft,
  isBusy,
  onDraftChange,
  onDecide,
}: Props) {
  const { offReason } = useOrgWork();
  const changes = stepChanges(current?.body ?? "", proposal.body ?? "");
  return (
    <section
      aria-label="Needs your decision"
      data-slot="skill-learning-sheet-decision"
      className="flex flex-col gap-3 rounded-xl border border-warning-border bg-warning-surface/60 p-3"
    >
      <Text variant="small" weight="medium" tone="primary">
        Needs your decision
      </Text>
      <Text variant="small" tone="secondary">
        {proposal.summary || proposal.description} — {proposal.state_reason}
      </Text>
      <ul
        data-slot="skill-learning-sheet-decision-list"
        className="flex flex-col gap-2"
        aria-label="Proposed changes by step"
      >
        {changes.map((change) => (
          <li
            key={change.step}
            data-slot="skill-learning-sheet-decision-item"
            className="rounded-md bg-surface p-2"
          >
            <Text variant="small" weight="medium" tone="primary">
              {change.step}
            </Text>
            {change.before ? (
              <Text variant="small" tone="muted" decoration="line-through">
                {change.before}
              </Text>
            ) : null}
            <Text variant="small" tone="primary">
              {change.after ?? "Removed"}
            </Text>
          </li>
        ))}
      </ul>
      <PackageFiles before={current?.files} after={proposal.files} />
      {hasPreviousDraft && !draft ? (
        <div
          data-slot="skill-learning-sheet-decision-recovery"
          className="flex flex-col gap-2"
        >
          <Text variant="small" tone="secondary">
            A newer proposal replaced the one you were editing. Your earlier
            draft is saved.
          </Text>
          <Button
            variant="secondary"
            size="small"
            disabled={isBusy}
            onClick={onRecoverDraft}
          >
            Bring back my draft
          </Button>
        </div>
      ) : null}
      <Input
        id={`decision-edit-${proposal.id}`}
        label="Edited alternative (optional)"
        labelVariant="small"
        type="textarea"
        rows={5}
        value={draft}
        disabled={isBusy}
        placeholder={stripFrontmatter(proposal.body ?? "").slice(0, 120)}
        onChange={(event) => onDraftChange(event.target.value)}
      />
      <div
        data-slot="skill-learning-sheet-decision-actions"
        className="flex flex-wrap gap-2"
      >
        <WorkButton
          offReason={offReason}
          variant="secondary"
          size="small"
          disabled={isBusy}
          onClick={() => onDecide(proposal.id, "keep_current")}
        >
          Keep current
        </WorkButton>
        <WorkButton
          offReason={offReason}
          variant="primary"
          size="small"
          disabled={isBusy}
          onClick={() => onDecide(proposal.id, "apply")}
        >
          Apply change
        </WorkButton>
        <WorkButton
          offReason={offReason}
          variant="ghost"
          size="small"
          disabled={isBusy || !draft.trim()}
          onClick={() => onDecide(proposal.id, "apply_edited")}
        >
          Apply edited alternative
        </WorkButton>
      </div>
    </section>
  );
}
