"use client";

import { useState } from "react";
import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import {
  type ExpertsLabels,
  useExpertsLabels,
} from "@/services/experts/experts-label";
import type { ChatRule, RuleScope } from "../../helpers";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  label: string;
  subjectName: string;
  expertName: string | null;
  rules: ChatRule[];
  loading: boolean;
  disabled: boolean;
  onApprove: (rule?: ChatRule, scope?: RuleScope) => void;
}

export function ApproveSplitButton({
  label,
  subjectName,
  expertName,
  rules,
  loading,
  disabled,
  onApprove,
}: Props) {
  const labels = useExpertsLabels();
  const [scope, setScope] = useState<RuleScope>("expert");
  const who = expertName ?? AUTOPILOT_NAME;
  const main = (
    <Button
      size="small"
      variant="primary"
      loading={loading}
      disabled={disabled}
      onClick={() => onApprove()}
      className={
        rules.length > 0 ? "min-w-0 flex-1 rounded-r-none pr-2.5" : "min-w-0"
      }
    >
      {loading ? "Approving…" : label}
    </Button>
  );
  if (rules.length === 0) return main;

  return (
    <div className="inline-flex">
      {main}
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button
            size="small"
            variant="primary"
            disabled={disabled}
            aria-label="More ways to approve"
            withTooltip={false}
            className="min-w-0 rounded-l-none border-l-foreground-secondary px-2"
          >
            <Icon icon={ArrowDown01Icon} size={14} aria-hidden />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="start" className="w-80">
          {rules.map((rule) => {
            const [title, detail] = ruleCopy(
              rule,
              scope,
              subjectName,
              who,
              labels,
            );
            return (
              <DropdownMenuItem
                key={rule}
                onSelect={() => onApprove(rule, scope)}
                className="flex flex-col items-start gap-0.5 py-2"
              >
                <Text variant="body" leading="5" as="span" tone="primary">
                  {title}
                </Text>
                <Text variant="small" leading="4" as="span" tone="muted">
                  {detail}
                </Text>
              </DropdownMenuItem>
            );
          })}
          <DropdownMenuSeparator />
          <DropdownMenuLabel className="text-caption font-normal text-foreground-tertiary">
            Applies to
          </DropdownMenuLabel>
          <DropdownMenuRadioGroup
            value={scope}
            onValueChange={(value) => setScope(value as RuleScope)}
          >
            {SCOPES.map((option) => (
              <DropdownMenuRadioItem
                key={option}
                value={option}
                // Picking a scope keeps the menu open so the action can follow.
                onSelect={(event) => event.preventDefault()}
                className="text-body text-foreground-strong"
              >
                {scopeLabel(option, who, labels)}
              </DropdownMenuRadioItem>
            ))}
          </DropdownMenuRadioGroup>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}

const SCOPES: RuleScope[] = ["chat", "expert", "team"];

function scopeLabel(scope: RuleScope, who: string, labels: ExpertsLabels) {
  if (scope === "chat") return "This chat";
  if (scope === "expert") return `${who}, every chat`;
  return labels.everyExpert;
}

// The supervisor is always Otto, whichever Expert's chat the card is in.
function ruleCopy(
  rule: ChatRule,
  scope: RuleScope,
  subject: string,
  who: string,
  labels: ExpertsLabels,
): [string, string] {
  if (rule === "allow") {
    const detail = {
      chat: `${who} won't ask again for this in this chat`,
      expert: `${who} won't ask again for this in any chat`,
      team: labels.noneAsks,
    }[scope];
    return [`Approve ${subject} from now on`, detail];
  }
  const runs = {
    chat: "each time it runs in this chat",
    expert: `each time ${who} runs it, in any chat`,
    team: labels.eachRun,
  }[scope];
  return [
    `Let ${AUTOPILOT_NAME} judge ${subject} from now on`,
    `A check decides ${runs}, and asks you only when it isn't sure`,
  ];
}
