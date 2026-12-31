import { AiBrain01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { getBioLead } from "@/app/(platform)/experts/[expertId]/components/ExpertOverview/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { useOverviewLine } from "./useOverviewLine";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  canManage: boolean;
  onReadSoul: () => void;
}

/** What the expert says of itself, and who brought it or who to ask. */
export function OverviewTab({ expert, team, canManage, onReadSoul }: Props) {
  const { line, hasFailed, retry } = useOverviewLine({
    expert,
    team,
    canManage,
  });

  return (
    <div className="flex max-w-4xl flex-col gap-2">
      {expert.bio ? <OwnWords text={getBioLead(expert.bio)} /> : null}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        {line ? (
          <Text variant="small" tone="muted">
            {line}
          </Text>
        ) : null}
        {/* Who manages the expert has "Edit Soul" over the tabs. */}
        {canManage ? null : (
          <Button
            variant="link"
            size="inline-xs"
            leadingIcon={AiBrain01Icon}
            onClick={onReadSoul}
          >
            Read {expert.name}&apos;s Soul
          </Button>
        )}
      </div>
      {line ? (
        <Text variant="small" tone="muted">
          {line}
        </Text>
      ) : null}
      {hasFailed ? (
        <div role="alert" className="flex flex-wrap items-center gap-3">
          <Text variant="small" tone="muted">
            Couldn&apos;t load who manages {nameInSentence(team.name)}&apos;s
            experts.
          </Text>
          <Button variant="secondary" size="small" onClick={retry}>
            Try again
          </Button>
        </div>
      ) : null}
    </div>
  );
}

// On a phone two lines of it, and a tap for the rest.
function OwnWords({ text }: { text: string }) {
  const isPhone = useBreakpoint() === "base";
  const [isWhole, setIsWhole] = useState(false);
  const words = (
    <Text
      variant="body-md"
      tone="secondary"
      className={isPhone && !isWhole ? "line-clamp-2" : undefined}
    >
      {text}
    </Text>
  );
  if (!isPhone) return words;
  return (
    <button
      type="button"
      aria-expanded={isWhole}
      onClick={() => setIsWhole(!isWhole)}
      className="rounded-md text-left outline-none focus-visible:ring-2 focus-visible:ring-focus"
    >
      {words}
    </button>
  );
}
