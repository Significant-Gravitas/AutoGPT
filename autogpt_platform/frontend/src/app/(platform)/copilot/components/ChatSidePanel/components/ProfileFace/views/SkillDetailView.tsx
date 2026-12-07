"use client";

import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { MessageResponse } from "@/components/organisms/Message/Message";
import { StackSection } from "../../../../WorkspaceFileCards/components/StackSection";
import { PanelViewHeader } from "../../PanelStack/PanelViewHeader";
import { useSkillDetail } from "./useSkillDetail";

interface Props {
  name: string;
  /** Null for Otto, whose skills are the library's. */
  expertId: string | null;
  onBack: () => void;
}

/** What a skill is: what it is for, the phrases that call it up and the
 *  instructions it follows. */
export function SkillDetailView({ name, expertId, onBack }: Props) {
  const { skill, isLoading, isError } = useSkillDetail(name, expertId);
  const triggers = skill?.triggers ?? [];

  return (
    <div className="flex flex-col gap-4 pt-2">
      <PanelViewHeader title={skill?.name ?? name} onBack={onBack} />
      {isLoading ? (
        <div className="flex flex-col gap-3">
          <Skeleton className="h-4 w-3/4 rounded" />
          <Skeleton className="h-48 w-full rounded-2xl" />
        </div>
      ) : isError || !skill ? (
        <Text variant="body" tone="muted" className="px-1 py-6 text-center">
          Couldn&apos;t load this skill.
        </Text>
      ) : (
        <div className="flex flex-col gap-6">
          <div className="flex flex-col gap-1 px-1">
            {/* The header cuts a long name; here it shows in full. */}
            <Text variant="body" mono tone="muted" className="break-all">
              {skill.name}
            </Text>
            {skill.description && (
              <Text variant="body" tone="secondary">
                {skill.description}
              </Text>
            )}
          </div>
          {triggers.length > 0 && (
            <StackSection title="Used when you say" plain>
              <div className="flex flex-wrap gap-1.5">
                {triggers.map((trigger) => (
                  <span
                    key={trigger}
                    className="flex max-w-full min-w-0 rounded-pill border border-border-base bg-surface px-2.5 py-0.5"
                  >
                    <OverflowText
                      value={trigger}
                      variant="body"
                      tone="secondary"
                      overflow="fade"
                    />
                  </span>
                ))}
              </div>
            </StackSection>
          )}
          <StackSection title="Instructions">
            <div className="min-w-0 px-2.5 py-2">
              {skill.body.trim() ? (
                <MessageResponse>{skill.body}</MessageResponse>
              ) : (
                <Text variant="body" tone="muted">
                  This skill has no instructions.
                </Text>
              )}
            </div>
          </StackSection>
        </div>
      )}
    </div>
  );
}
