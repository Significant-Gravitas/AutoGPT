"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { cn } from "@/lib/utils";
import { getExpertTitle } from "@/services/experts/expert-role-label";
import { getCopilotHref } from "@/services/org-team/builder";
import { LinkSquare01Icon } from "@hugeicons/core-free-icons";
import Link from "next/link";
import { useCopilotTenantScope } from "../../../../../CopilotTenantScopeContext";
import { useExpertMap } from "../../../../../useExpertMap";
import { CARD, StatusPill } from "../../../ResultCards";
import { asObject, str } from "../../../resultHelpers";
import { SubSessionLive } from "../../SubSessionLive";
import { useDelegatedSessionId } from "../../useDelegatedSessionId";
import { useLiveSubSession } from "../../useLiveSubSession";

interface Props {
  input: unknown;
  minimal?: boolean;
}

/** The card for a delegated run that hasn't returned yet. A blocking
 *  delegate/handoff yields no tool output while the teammate works, so
 *  everything comes from the tool INPUT: delegate/handoff carry expert_id +
 *  prompt, get_sub_session_result carries the exact sub_session_id. When
 *  only the expert is known, their currently-processing session is found by
 *  polling their session list; when only the session is known, the expert
 *  is read off the polled session itself. Swapped for the full
 *  SubSessionCard the moment the tool returns. */
export function SubSessionPendingCard({ input, minimal = false }: Props) {
  const scope = useCopilotTenantScope();
  const { expertsById } = useExpertMap();
  const args = asObject(input) ?? {};
  const inputExpertId = str(args, "expert_id");
  const prompt = str(args, "prompt");
  const inputSessionId = str(args, "sub_session_id") ?? str(args, "session_id");
  const discoveredId = useDelegatedSessionId(
    inputSessionId ? null : inputExpertId,
  );
  const liveSessionId = inputSessionId ?? discoveredId;
  // Same query key as the live view below, so a full card polls once.
  const {
    session: liveSession,
    isError,
    isPaused,
  } = useLiveSubSession(liveSessionId ?? "", !!liveSessionId);
  const expertId = inputExpertId ?? liveSession?.expert_id ?? null;
  const expert = expertId ? expertsById.get(expertId) : undefined;
  const roleLabel = getExpertTitle(expert?.jobTitle, expert?.role);

  return (
    <div className={cn(CARD, "w-full rounded-2xl p-2.5")}>
      <div className="flex items-center gap-2.5">
        <ExpertAvatar
          name={expert?.name ?? "Expert"}
          avatarUrl={expert?.avatarUrl ?? null}
          color={expert?.color}
          size={28}
        />
        <Text
          variant="body"
          weight="medium"
          leading="5"
          tone="emphasis"
          className="min-w-0 flex-1 truncate"
        >
          {expert?.name ?? "Expert"}
          {roleLabel && (
            <span className="ml-1.5 font-normal text-foreground-subtle">
              {roleLabel}
            </span>
          )}
        </Text>
        {/* Once the poll dies the card no longer knows the run is going —
            keeping the spinner up would be a guess dressed as a fact. */}
        <StatusPill
          status={isError || isPaused ? "unknown" : "running"}
          className="text-body"
        />
        {liveSessionId && (
          <Link
            href={getCopilotHref(
              liveSessionId,
              liveSession?.organization_id ?? scope.organizationId,
              liveSession?.team_id ?? scope.teamId,
            )}
            aria-label="Open sub-session"
            className="shrink-0 rounded-pill p-1 text-foreground-subtle transition-colors hover:bg-surface-hover hover:text-foreground-body"
          >
            <Icon icon={LinkSquare01Icon} size={14} />
          </Link>
        )}
      </div>
      {!minimal && prompt && (
        <p className="mt-1.5 line-clamp-2 pl-9 text-body text-foreground-tertiary">
          {prompt}
        </p>
      )}
      {!minimal && liveSessionId && (
        <SubSessionLive subSessionId={liveSessionId} active />
      )}
    </div>
  );
}
