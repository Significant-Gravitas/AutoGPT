import { ArrowRight01Icon, SquareLock02Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Progress } from "@/components/atoms/Progress/Progress";
import { Text } from "@/components/atoms/Text/Text";

import { formatCents } from "../../../../../helpers";

interface Props {
  tile: ReactNode;
  name: string;
  // A quiet word after the name: "Everyone", "Company-wide".
  note?: string;
  isPrivate?: boolean;
  // Under the name, on a computer.
  detail?: string;
  cents: number;
  totalCents: number;
  // Every row keeps an arrow's room in a list where some rows open.
  isInOpeningList?: boolean;
  onOpen?: () => void;
}

// A team's or a person's share: its bar beside the name on a computer, under
// it on a phone.
export function SpendRow({ onOpen, ...row }: Props) {
  const layout =
    "flex w-full flex-wrap items-center gap-x-3 gap-y-2 px-5 py-3 text-left sm:px-6";
  return (
    <li data-testid="spend-row">
      {onOpen ? (
        <button
          type="button"
          onClick={onOpen}
          className={`${layout} transition-colors hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none focus-visible:ring-inset`}
        >
          <RowContent {...row} hasArrow />
        </button>
      ) : (
        <div className={layout}>
          <RowContent {...row} />
        </div>
      )}
    </li>
  );
}

function RowContent({
  tile,
  name,
  note,
  isPrivate = false,
  detail,
  cents,
  totalCents,
  isInOpeningList = false,
  hasArrow = false,
}: Omit<Props, "onOpen"> & { hasArrow?: boolean }) {
  return (
    <>
      <span className="flex min-w-0 flex-1 items-center gap-3">
        {tile}
        <span className="flex min-w-0 flex-1 flex-col">
          <span className="flex min-w-0 items-baseline gap-2">
            <Text
              variant="body"
              weight="medium"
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
          {detail ? (
            <Text
              variant="small"
              tone="muted"
              as="span"
              className="truncate max-md:hidden"
            >
              {detail}
            </Text>
          ) : null}
        </span>
      </span>
      <span
        aria-hidden
        className="order-last w-full max-md:pl-9 md:order-none md:w-64"
      >
        <Progress
          value={totalCents > 0 ? (cents / totalCents) * 100 : 0}
          track="subtle"
          roundedFill
          className="h-1"
        />
      </span>
      <Text
        variant="body"
        weight="medium"
        tone="primary"
        as="span"
        tabular
        className="shrink-0 text-right whitespace-nowrap md:w-28"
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

export function PrivateMark() {
  return (
    <span className="shrink-0 self-center">
      <Icon icon={SquareLock02Icon} size={12} tone="muted" aria-hidden />
      <span className="sr-only">Private</span>
    </span>
  );
}
