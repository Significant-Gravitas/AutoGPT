"use client";

import { MoreHorizontalIcon } from "@hugeicons/core-free-icons";
import { useRouter } from "next/navigation";
import type { ReactNode } from "react";

import type { ExpertIdentity } from "@/app/(platform)/copilot/useExpertMap";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";

import { newChatInTeam } from "../../../../startInTeam";
import { ChatFace } from "../ChatFace";
import { MoreExperts } from "./MoreExperts";
import { useFittingPills } from "./useFittingPills";

const OTTO = "otto";
const PILL_CLASS =
  "h-10 shrink-0 items-center rounded-2xl border border-border-base bg-surface text-foreground-body shadow-sm transition-colors duration-fast hover:border-border-strong hover:bg-surface-muted focus-visible:ring-1 focus-visible:ring-focus focus-visible:outline-none disabled:pointer-events-none disabled:opacity-40";

interface Props {
  orgID: string;
  teamID: string;
  experts: ExpertIdentity[];
}

/** Otto, then the person's own experts, as many as fit on one line. The team's
 *  experts aren't here: nobody can chat with one yet. */
export function StartChatRow({ orgID, teamID, experts }: Props) {
  const router = useRouter();
  const { readOnlyReason } = useOrgPlanStatus(orgID);
  const { rowRef, fitting } = useFittingPills([
    OTTO,
    ...experts.map((expert) => expert.id),
  ]);
  const shown = experts.slice(0, Math.max(fitting - 1, 0));
  const rest = experts.slice(shown.length);
  const isOff = readOnlyReason !== null;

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
        <Pill disabled={isOff} onClick={() => start(null)}>
          <ChatFace expert={null} size={28} />
          {AUTOPILOT_NAME}
        </Pill>
        {shown.map((expert) => (
          <Pill
            key={expert.id}
            disabled={isOff}
            onClick={() => start(expert.id)}
          >
            <ChatFace expert={expert} size={28} />
            {expert.name}
          </Pill>
        ))}
        {rest.length ? (
          <MoreExperts experts={rest} onPick={start}>
            <button
              type="button"
              aria-label="More experts"
              disabled={isOff}
              className={`inline-flex w-10 justify-center ${PILL_CLASS}`}
            >
              <Icon icon={MoreHorizontalIcon} size={16} tone="secondary" />
            </button>
          </MoreExperts>
        ) : null}
      </div>
      {isOff ? (
        <Text variant="small" tone="secondary">
          {readOnlyReason}
        </Text>
      ) : null}
    </section>
  );
}

interface PillProps {
  disabled: boolean;
  onClick: () => void;
  children: ReactNode;
}

function Pill({ disabled, onClick, children }: PillProps) {
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      className={`inline-flex gap-2 pr-3 pl-1.5 text-body font-medium ${PILL_CLASS}`}
    >
      {children}
    </button>
  );
}
