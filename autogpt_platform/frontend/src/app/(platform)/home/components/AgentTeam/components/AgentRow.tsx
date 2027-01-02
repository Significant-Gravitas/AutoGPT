import { useNextRun } from "@/app/(platform)/components/PlanLine/useNextRun";
import type { HomeAgentStatus } from "@/app/api/__generated__/models/homeAgentStatus";
import { Button } from "@/components/atoms/Button/Button";
import { BubbleChatIcon, Settings01Icon } from "@hugeicons/core-free-icons";
import { Text } from "@/components/atoms/Text/Text";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { trackFunnel } from "@/services/experts/experts-analytics";
import { formatWeeklySpend } from "../../../helpers";
import { formatUntil } from "../../NowNext/helpers";
import { StatusBadge } from "./StatusBadge";

interface Props {
  agent: HomeAgentStatus;
}

/** One expert with its status and two ways in. The detail line is gone:
 *  anything that needs doing is already spelled out under Needs you. */
export function AgentRow({ agent }: Props) {
  const spend = formatWeeklySpend(agent.spend_cents);
  // It can't tell a run that repeats from a single one.
  const { paused, onlyIf } = useNextRun(undefined, { canBeOnce: true });
  const nextRun = agent.next_run_time
    ? (paused ?? `Next run ${formatUntil(agent.next_run_time)}${onlyIf}`)
    : null;
  const secondLine = [spend, nextRun].filter(Boolean).join(" · ");

  return (
    <div className="flex min-w-0 items-center gap-3 px-4 py-2.5">
      <ExpertAvatar
        name={agent.expert.name}
        avatarUrl={agent.expert.avatar_url}
        size={32}
      />
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-2">
          <Text
            variant="body"
            weight="medium"
            leading="5"
            tone="primary"
            className="truncate"
          >
            {agent.expert.name}
          </Text>
          <StatusBadge status={agent.status} />
        </div>
        <Text variant="small" tone="secondary" className="break-words">
          {agent.detail || "No status details available."}{" "}
          {agent.status === "failed"
            ? "Open Manage to inspect recent work."
            : agent.status === "needs_setup"
              ? "Open Manage to finish setup."
              : agent.status === "paused"
                ? "Open Manage to review settings."
                : "Open Chat to give instructions."}
        </Text>
        {secondLine ? (
          <Text
            variant="small"
            leading="4"
            tone="muted"
            tabular
            // What the run hangs on stays in sight.
            className={onlyIf ? "break-words" : "truncate"}
          >
            {secondLine}
          </Text>
        ) : null}
      </div>
      <div className="flex shrink-0 items-center gap-1.5">
        {/* Icon-only: the atom shows the aria-label as a hover tooltip. */}
        <Button
          as="NextLink"
          href={`/copilot?expertId=${agent.expert.id}`}
          variant="icon"
          size="icon-sm"
          shape="soft"
          leadingIcon={BubbleChatIcon}
          aria-label={`Chat with ${agent.expert.name}`}
        />
        <Button
          as="NextLink"
          href={`/experts/${agent.expert.id}`}
          variant="icon"
          size="icon-sm"
          shape="soft"
          leadingIcon={Settings01Icon}
          aria-label={`Manage ${agent.expert.name}`}
          onClick={() =>
            trackFunnel("home_team_member_clicked", {
              expert_id: agent.expert.id,
            })
          }
        />
      </div>
    </div>
  );
}
