import { PauseCircleIcon, Tick02Icon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { plural } from "../../../../org-dates";

const STOPPED = [
  "Workflow runs and schedules",
  "New chats and new messages",
  "Inviting people",
];

interface Props {
  memberCount: number;
}

export function StoppedAndKept({ memberCount }: Props) {
  const kept = [
    "Every workflow, chat and file",
    memberCount > 1
      ? `All ${plural(memberCount, "member")}, their teams and roles`
      : "Its members, their teams and roles",
    "Schedules, which start again by themselves",
  ];
  return (
    <div className="grid gap-x-10 gap-y-4 border-t border-separator pt-4 sm:grid-cols-2">
      <List title="Stopped until it's renewed" items={STOPPED} />
      <List title="Kept" items={kept} isKept />
    </div>
  );
}

interface ListProps {
  title: string;
  items: string[];
  isKept?: boolean;
}

function List({ title, items, isKept = false }: ListProps) {
  return (
    <div className="flex flex-col gap-2">
      <Text variant="small" tone="muted" as="h3">
        {title}
      </Text>
      <ul className="flex flex-col gap-1.5" aria-label={title}>
        {items.map((item) => (
          <li key={item} className="flex items-start gap-2">
            <Icon
              icon={isKept ? Tick02Icon : PauseCircleIcon}
              size={16}
              tone={isKept ? "success" : "muted"}
              className="mt-0.5 shrink-0"
            />
            <Text variant="body" tone="body" as="span">
              {item}
            </Text>
          </li>
        ))}
      </ul>
    </div>
  );
}
