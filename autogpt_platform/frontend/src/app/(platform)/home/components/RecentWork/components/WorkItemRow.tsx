import Link from "next/link";
import type { HomeRecentWorkItem } from "@/app/api/__generated__/models/homeRecentWorkItem";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { formatWorkTime, getWorkItemIcon } from "../helpers";

interface Props {
  item: HomeRecentWorkItem;
  timezone: string;
}

const ROW_CLASS = "flex items-center gap-2";

export function WorkItemRow({ item, timezone }: Props) {
  const content = (
    <>
      <span className="flex size-[18px] shrink-0 items-center justify-center text-foreground-subtle">
        <Icon
          icon={getWorkItemIcon(item.category)}
          size={13}
          aria-hidden="true"
        />
      </span>
      <Text
        variant="body"
        leading="5"
        tone="secondary"
        className="min-w-0 flex-1 truncate"
      >
        {item.title}
      </Text>
      <Text variant="small" as="span" tone="muted" tabular className="shrink-0">
        {item.provider ? `${item.provider} · ` : ""}
        {formatWorkTime(item.occurred_at, timezone)}
      </Text>
    </>
  );

  if (!item.link) {
    return (
      <div data-testid="home-work-item" className={ROW_CLASS}>
        {content}
      </div>
    );
  }
  return (
    <Link
      href={item.link}
      title={item.session_title ?? undefined}
      data-testid="home-work-item"
      className={cn(
        ROW_CLASS,
        "-mx-1 rounded px-1 transition-colors outline-none hover:bg-surface-muted focus-visible:bg-surface-muted",
      )}
    >
      {content}
    </Link>
  );
}
