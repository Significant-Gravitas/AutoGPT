import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { AutopilotAvatar } from "@/components/molecules/AutopilotAvatar/AutopilotAvatar";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  BubbleChatIcon,
  Calendar03Icon,
  FlashIcon,
  SparklesIcon,
} from "@hugeicons/core-free-icons";
import { cn } from "@/lib/utils";
import { useExpertsLabels } from "@/services/experts/experts-label";
import Link from "next/link";
import { useId } from "react";
import { AUTOPILOT_ROLE } from "../helpers";
import {
  CHIP_SHAPE,
  CHIP_SIZE,
} from "@/app/(platform)/marketplace/components/CategoryChip/CategoryChip";
import { categoryTagStyle } from "@/app/(platform)/marketplace/components/CategoryChip/CategoryTag";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { AUTOPILOT_HEX } from "@/components/molecules/ExpertAvatar/colors";
import { CardStat, CardStats } from "./CardStats";
import { ExpertCover } from "./ExpertTeamCard/components/ExpertCover";

const AUTOPILOT_COVER_COLOR = AUTOPILOT_HEX;

interface Props {
  skillCount: number;
  scheduleCount: number;
  workflowCount: number;
  companyName: string | null;
  chatOffReason: string | null;
  onChat: () => void;
}

export function AutopilotCard({
  skillCount,
  scheduleCount,
  workflowCount,
  companyName,
  chatOffReason,
  onChat,
}: Props) {
  const totalsID = useId();
  const words = useExpertsLabels();
  const hasTotals = skillCount + scheduleCount + workflowCount > 0;
  const totalsLine = companyName
    ? `Built in. Everyone at ${companyName} has ${AUTOPILOT_NAME}.`
    : hasTotals
      ? words.across
      : null;

  return (
    <section
      aria-label={AUTOPILOT_NAME}
      className="flex flex-col overflow-hidden rounded-2xl bg-surface smooth-shadow-ring-sm"
    >
      {/* The aria-label replaces the link's content, so the totals and
          their label reach a screen reader as its description. */}
      <Link
        href="/experts/autopilot"
        aria-label={`View ${AUTOPILOT_NAME}`}
        aria-describedby={totalsLine ? totalsID : undefined}
        className="flex flex-1 flex-col items-start p-2 pb-4"
      >
        <ExpertCover color={AUTOPILOT_COVER_COLOR} status="built-in" />

        <div className="flex w-full items-start gap-3 px-2">
          <AutopilotAvatar
            size={88}
            backgroundColor={AUTOPILOT_COVER_COLOR}
            // oxlint-disable-next-line design-system/no-restyle -- AutopilotAvatar has no bordered variant (src/components is P9's)
            className="relative z-raised -mt-12 ml-1 rounded-full border border-border-base ring-4 ring-surface"
          />
        </div>

        <div className="mt-2 flex w-full flex-col items-start gap-1 px-2 pl-5 text-left">
          <Text
            variant="lead"
            weight="medium"
            tone="primary"
            className="mb-1 w-full truncate"
          >
            {AUTOPILOT_NAME}
          </Text>
          {/* Not a category, but it sits in the same row as the experts'
              topic tags and should not read as a different kind of thing. */}
          <span
            className={cn(CHIP_SHAPE, CHIP_SIZE.small, "h-[22px] max-w-full")}
            // oxlint-disable-next-line design-system/no-inline-styles -- the tag colour is per-topic data from marketplace's categoryTagStyle (P7)
            style={categoryTagStyle(AUTOPILOT_COVER_COLOR)}
          >
            <Icon icon={SparklesIcon} size={12} className="shrink-0" />
            <span className="truncate">{AUTOPILOT_ROLE}</span>
          </span>
          <Text
            variant="body"
            tone="muted"
            className="mt-1 line-clamp-2 min-h-[2lh]"
          >
            {words.ottoBlurb}
          </Text>
        </div>

        <div id={totalsID} className="w-full px-2 pl-5">
          <CardStats className="mt-3 w-full">
            <CardStat
              icon={Calendar03Icon}
              label="Schedules"
              singular="schedule"
              count={scheduleCount}
            />
            <CardStat
              icon={SparklesIcon}
              label="Skills"
              singular="skill"
              count={skillCount}
            />
            <CardStat
              icon={FlashIcon}
              label="Workflows"
              singular="workflow"
              count={workflowCount}
            />
          </CardStats>
          {totalsLine ? (
            <Text variant="small" tone="muted" className="mt-1">
              {totalsLine}
            </Text>
          ) : null}
        </div>
      </Link>

      <div className="flex items-center gap-2 px-4 pb-4">
        <ReadOnlyReasonTooltip reason={chatOffReason} className="flex-1">
          <Button
            variant="secondary"
            size="small"
            className="flex-1"
            leadingIcon={BubbleChatIcon}
            disabled={chatOffReason !== null}
            onClick={onChat}
          >
            Chat
          </Button>
        </ReadOnlyReasonTooltip>
      </div>
    </section>
  );
}
