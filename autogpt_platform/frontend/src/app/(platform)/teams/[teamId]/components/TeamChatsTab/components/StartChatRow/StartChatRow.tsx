"use client";

import { MoreHorizontalIcon } from "@hugeicons/core-free-icons";
import { useRouter } from "next/navigation";
import type { ComponentProps, ReactNode } from "react";

import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { useChatWork } from "@/app/(platform)/components/PlanLine/useChatWork";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";

import { newChatInTeam } from "../../../../startInTeam";
import type { OwnExpert } from "../../../../../useOwnExpertsHere";
import { ChatFace } from "../ChatFace";
import { MoreExperts } from "./MoreExperts";
import { useFittingPills } from "./useFittingPills";

const OTTO = "otto";
const PILL_CLASS =
  "h-10 shrink-0 items-center rounded-2xl border border-border-base bg-surface text-foreground-body shadow-sm transition-colors duration-fast hover:border-border-strong hover:bg-surface-muted focus-visible:ring-1 focus-visible:ring-focus focus-visible:outline-none disabled:pointer-events-none disabled:opacity-40";

interface Props {
  orgID: string;
  teamID: string;
  experts: OwnExpert[];
}

/** Otto, then the person's own experts in this team, as many as fit on one
 *  line. The team's experts aren't here: nobody can chat with one yet. */
export function StartChatRow({ orgID, teamID, experts }: Props) {
  const router = useRouter();
  const { offReason } = useChatWork(orgID);
  const { rowRef, fitting } = useFittingPills([
    OTTO,
    ...experts.map((expert) => expert.id),
  ]);
  const shown = experts.slice(0, Math.max(fitting - 1, 0));
  const rest = experts.slice(shown.length);
  const isOff = offReason !== null;

  function start(expertID: string | null) {
    router.push(newChatInTeam(orgID, teamID, expertID));
  }

  return (
    <section
      aria-label="Start a chat with"
      className="flex min-w-0 flex-col gap-2"
    >
      <Text
        variant="small"
        weight="medium"
        tone={isOff ? "disabled" : "secondary"}
      >
        Start a chat with
      </Text>
      <div ref={rowRef} className="flex min-w-0 items-center gap-2">
        <Pill offReason={offReason} onClick={() => start(null)}>
          <ChatFace expert={null} size={28} />
          {AUTOPILOT_NAME}
        </Pill>
        {shown.map((expert) => (
          <Pill
            key={expert.id}
            offReason={offReason}
            onClick={() => start(expert.id)}
          >
            <ChatFace expert={expert} size={28} />
            {expert.name}
          </Pill>
        ))}
        {rest.length && offReason ? (
          <ReadOnlyReasonTooltip reason={offReason}>
            <MoreButton disabled />
          </ReadOnlyReasonTooltip>
        ) : rest.length ? (
          <MoreExperts experts={rest} onPick={start}>
            <MoreButton />
          </MoreExperts>
        ) : null}
      </div>
      {isOff ? <PlanLine organizationID={orgID} /> : null}
    </section>
  );
}

interface PillProps {
  offReason: string | null;
  onClick: () => void;
  children: ReactNode;
}

function Pill({ offReason, onClick, children }: PillProps) {
  return (
    <ReadOnlyReasonTooltip reason={offReason}>
      <button
        type="button"
        disabled={offReason !== null}
        onClick={onClick}
        className={`inline-flex gap-2 pr-3 pl-1.5 text-body font-medium ${PILL_CLASS}`}
      >
        {children}
      </button>
    </ReadOnlyReasonTooltip>
  );
}

function MoreButton(props: ComponentProps<"button">) {
  return (
    <button
      type="button"
      aria-label="More experts"
      className={`inline-flex w-10 justify-center ${PILL_CLASS}`}
      {...props}
    >
      <Icon icon={MoreHorizontalIcon} size={16} tone="secondary" />
    </button>
  );
}
