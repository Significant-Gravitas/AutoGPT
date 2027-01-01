"use client";

import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { useChatWork } from "@/app/(platform)/components/PlanLine/useChatWork";
import { Button } from "@/components/atoms/Button/Button";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Text } from "@/components/atoms/Text/Text";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { NEW_SKILL_PROMPT } from "../guidedPrompts";
import { EmptySkills } from "./components/EmptySkills/EmptySkills";
import { SharedFiles } from "./components/SharedFiles/SharedFiles";
import { SkillListItem } from "./components/SkillListItem/SkillListItem";
import { UploadSkillButton } from "./components/UploadSkillButton/UploadSkillButton";
import { useSkillsPanel } from "./useSkillsPanel";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  onGuidedPrompt: (prompt: string) => void;
  withHeading?: boolean;
}

export function SkillsPanel({ onGuidedPrompt, withHeading = true }: Props) {
  const { skills, isLoading, error, newSkillName, handleSkillUploaded } =
    useSkillsPanel();
  // A new skill is made in a chat.
  const { offReason: chatOffReason } = useChatWork();

  return (
    <section className="space-y-6">
      <header className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="flex min-w-0 flex-col gap-2">
          {withHeading && <Text variant="h2">Skills</Text>}
          <Text variant="body" tone="muted">
            Reusable playbooks your experts follow. Review your skills, import a
            new one, or delete one you no longer need.
          </Text>
        </div>
        <div className="flex flex-shrink-0 items-center gap-2">
          <UploadSkillButton onUploaded={handleSkillUploaded} />
          {chatOffReason ? (
            <WorkButton
              offReason={chatOffReason}
              variant="primary"
              size="small"
              leadingIcon={PlusSignIcon}
            >
              New skill
            </WorkButton>
          ) : (
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant="primary"
                  size="small"
                  onClick={() => onGuidedPrompt(NEW_SKILL_PROMPT)}
                  data-testid="skill-new-button"
                >
                  <Icon icon={PlusSignIcon} className="mr-1 h-4 w-4" />
                  New skill
                </Button>
              </TooltipTrigger>
              <TooltipContent side="bottom">
                Create a new skill in chat
              </TooltipContent>
            </Tooltip>
          )}
        </div>
      </header>
      {withHeading ? <PlanLine place="skills" /> : null}

      {error ? (
        <ErrorCard
          responseError={{
            message:
              error instanceof Error ? error.message : "Failed to load skills",
          }}
          context="skills"
        />
      ) : isLoading ? (
        <div
          className="flex items-center justify-center py-16"
          data-testid="skills-loading"
        >
          <LoadingSpinner />
        </div>
      ) : skills.length === 0 ? (
        <EmptySkills />
      ) : (
        <ul
          className="flex flex-col gap-3"
          data-testid="skills-list"
          aria-label="Skills"
        >
          {skills.map((skill) => (
            <li key={skill.name}>
              <SkillListItem
                skill={skill}
                isNew={skill.name === newSkillName}
              />
            </li>
          ))}
        </ul>
      )}

      <SharedFiles />
    </section>
  );
}
