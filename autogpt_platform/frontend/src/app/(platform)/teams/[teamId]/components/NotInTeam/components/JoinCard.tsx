import {
  Logout03Icon,
  UserMultipleIcon,
  WorkflowIcon,
} from "@hugeicons/core-free-icons";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { teamInSentence } from "../../../../helpers";
import { useJoinTeam } from "../useJoinTeam";

const LINES = [
  {
    icon: WorkflowIcon,
    text: "Joining lets you use its workflows and see its experts.",
  },
  { icon: UserMultipleIcon, text: "Its members will see that you joined." },
  {
    icon: Logout03Icon,
    text: "You can leave later. Leaving deletes what is yours there, such as your chats and files. You'll see the list first.",
  },
];

interface Props {
  orgID: string;
  team: TeamResponse;
}

/** Where a member has their own box: what joining would give. */
export function JoinCard({ orgID, team }: Props) {
  const { join, isJoining } = useJoinTeam({ orgID, team });
  const teamName = teamInSentence(team.name);

  return (
    <section className="flex flex-col items-start gap-3 rounded-2xl border border-dashed border-border-strong p-4">
      <div className="flex min-w-0 flex-col gap-1">
        <Text variant="body" weight="medium" as="h2">
          You&apos;re not in {teamName}
        </Text>
        <Text variant="small" tone="secondary">
          Join and this box is yours: your chats and files in {teamName}, which
          only you see.
        </Text>
      </div>
      <ul className="flex flex-col gap-1.5">
        {LINES.map(({ icon, text }) => (
          <li key={text} className="flex items-start gap-2">
            <Icon
              icon={icon}
              size={14}
              tone="secondary"
              className="mt-0.5 shrink-0"
            />
            <Text variant="small" tone="secondary">
              {text}
            </Text>
          </li>
        ))}
      </ul>
      <Button size="small" loading={isJoining} onClick={() => void join()}>
        Join {teamName}
      </Button>
    </section>
  );
}
