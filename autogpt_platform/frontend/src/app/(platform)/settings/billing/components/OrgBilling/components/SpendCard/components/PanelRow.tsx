import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Progress } from "@/components/atoms/Progress/Progress";
import { Text } from "@/components/atoms/Text/Text";

import { formatCents } from "../../../../../helpers";
import { PrivateMark } from "./SpendRow";

interface Props {
  tile: ReactNode;
  name: string;
  note?: string;
  isPrivate?: boolean;
  cents: number;
  totalCents: number;
  isInOpeningList?: boolean;
  onOpen?: () => void;
}

export function PanelRow({ onOpen, ...row }: Props) {
  const layout = "flex w-full items-center gap-3 py-2.5 text-left";
  return (
    <li>
      {onOpen ? (
        <button
          type="button"
          onClick={onOpen}
          className={`${layout} rounded-sm transition-colors hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none`}
        >
          <Content {...row} hasArrow />
        </button>
      ) : (
        <div className={layout}>
          <Content {...row} />
        </div>
      )}
    </li>
  );
}

function Content({
  tile,
  name,
  note,
  isPrivate = false,
  cents,
  totalCents,
  isInOpeningList = false,
  hasArrow = false,
}: Omit<Props, "onOpen"> & { hasArrow?: boolean }) {
  return (
    <>
      {tile}
      <span className="flex min-w-0 flex-1 items-baseline gap-2">
        <Text
          variant="body"
          tone="primary"
          as="span"
          className="truncate"
          data-testid="spend-name"
        >
          {name}
        </Text>
        {isPrivate ? <PrivateMark /> : null}
        {note ? (
          <Text variant="small" tone="muted" as="span" className="shrink-0">
            {note}
          </Text>
        ) : null}
      </span>
      <span aria-hidden className="w-16 max-md:hidden">
        <Progress
          value={totalCents > 0 ? (cents / totalCents) * 100 : 0}
          track="subtle"
          roundedFill
          className="h-1"
        />
      </span>
      <Text
        variant="body"
        tone="primary"
        as="span"
        tabular
        className="w-20 shrink-0 text-right whitespace-nowrap"
      >
        {formatCents(cents)}
      </Text>
      {hasArrow ? (
        <Icon
          icon={ArrowRight01Icon}
          size={16}
          tone="muted"
          className="shrink-0"
        />
      ) : isInOpeningList ? (
        <span className="w-4 shrink-0" />
      ) : null}
    </>
  );
}
