import { AiBrain01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { getBioLead } from "@/app/(platform)/experts/[expertId]/components/ExpertOverview/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { useOverviewLine } from "./useOverviewLine";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  canManage: boolean;
  onReadSoul: () => void;
}

/** What the expert says of itself, and who brought it or who to ask. */
export function OverviewTab({ expert, team, canManage, onReadSoul }: Props) {
  const line = useOverviewLine({ expert, team, canManage });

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
    </div>
  );
}

// On a phone two lines of it, and a tap for the rest.
function OwnWords({ text }: { text: string }) {
  const [isWhole, setIsWhole] = useState(false);
  return (
    <button
      type="button"
      aria-expanded={isWhole}
      onClick={() => setIsWhole(!isWhole)}
      className="rounded-md text-left outline-none focus-visible:ring-2 focus-visible:ring-focus sm:pointer-events-none"
    >
      <Text
        variant="body-md"
        tone="secondary"
        className={isWhole ? undefined : "max-sm:line-clamp-2"}
      >
        {text}
      </Text>
    </button>
  );
}
