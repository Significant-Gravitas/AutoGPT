"use client";

import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { SkillVersionSummary } from "@/app/api/__generated__/models/skillVersionSummary";
import { Button } from "@/components/atoms/Button/Button";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Text } from "@/components/atoms/Text/Text";
import { canRestore } from "@/services/skill-learning/helpers";

interface Props {
  versions: SkillVersionSummary[];
  currentVersionId: string | null;
  isBusy: boolean;
  onRestore: (versionId: string) => void;
  onSelect: (versionId: string) => void;
}

export function HistoryView({
  versions,
  currentVersionId,
  isBusy,
  onRestore,
  onSelect,
}: Props) {
  const { offReason } = useOrgWork();
  return (
    <div
      data-slot="skill-learning-sheet-history"
      className="flex flex-col gap-3"
    >
      <Text variant="small" tone="muted">
        Restoring affects future use only and cannot undo actions already taken.
        The current version stays in history.
      </Text>
      <ul
        data-slot="skill-learning-sheet-history-list"
        className="flex flex-col gap-2"
        aria-label="Version history"
      >
        {versions.map((version) => {
          const restorable = canRestore(version, currentVersionId);
          return (
            <li
              key={version.id}
              data-slot="skill-learning-sheet-history-item"
              className="flex flex-col gap-1 rounded-lg bg-surface-muted p-3 sm:flex-row sm:items-center sm:justify-between"
            >
              <div
                data-slot="skill-learning-sheet-history-item-info"
                className="min-w-0"
              >
                <Text variant="small" weight="medium" tone="primary">
                  v{version.version} · {version.origin_label}
                  {version.id === currentVersionId ? " · current" : ""}
                </Text>
                <Text variant="small" tone="muted">
                  {version.state_label} ·{" "}
                  <RelativeTime date={version.created_at} />
                  {version.summary ? ` · ${version.summary}` : ""}
                </Text>
              </div>
              <div
                data-slot="skill-learning-sheet-history-item-actions"
                className="flex shrink-0 gap-2"
              >
                <Button
                  variant="ghost"
                  size="small"
                  onClick={() => onSelect(version.id)}
                >
                  View
                </Button>
                {restorable ? (
                  <WorkButton
                    offReason={offReason}
                    variant="secondary"
                    size="small"
                    disabled={isBusy}
                    onClick={() => onRestore(version.id)}
                    aria-label={`Restore v${version.version}`}
                  >
                    Restore
                  </WorkButton>
                ) : null}
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
