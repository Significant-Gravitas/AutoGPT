import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import type { Tone } from "@/components/styles/tones";
import { cn } from "@/lib/utils";

interface Props {
  picture: ReactNode;
  title: string;
  titleTone: Tone;
  isTitleStrong?: boolean;
  detail: string;
  role: ReactNode;
  when: ReactNode;
  // Which of the two a phone shows under the title.
  phoneShows: "role" | "when";
  onOpen?: () => void;
  // The row's button, to give focus back to.
  buttonId?: string;
}

// One person or invitation: on a computer in the columns GroupHeading names,
// on a phone the title over one line.
export function ListRow({
  picture,
  title,
  titleTone,
  isTitleStrong = false,
  detail,
  role,
  when,
  phoneShows,
  onOpen,
  buttonId,
}: Props) {
  const row = (
    <span className="grid w-full grid-cols-[2rem_minmax(0,1fr)_1rem] items-center gap-x-3 py-2 text-left lg:grid-cols-[2rem_minmax(0,1fr)_10.75rem_8.75rem_1rem]">
      <span className="row-span-2">{picture}</span>
      <Text
        as="span"
        variant="body"
        weight={isTitleStrong ? "medium" : "normal"}
        tone={titleTone}
        className="col-start-2 block truncate"
      >
        {title}
      </Text>
      <Text
        as="span"
        variant="small"
        tone="muted"
        className="col-start-2 row-start-2 hidden truncate lg:block"
      >
        {detail}
      </Text>
      <span
        className={cn(
          "col-start-2 row-start-2 min-w-0 text-caption lg:col-start-3 lg:row-span-2 lg:row-start-1 lg:block lg:text-body",
          phoneShows !== "role" && "hidden",
        )}
      >
        {role}
      </span>
      <span
        className={cn(
          "col-start-2 row-start-2 min-w-0 text-caption lg:col-start-4 lg:row-span-2 lg:row-start-1 lg:block lg:text-body",
          phoneShows !== "when" && "hidden",
        )}
      >
        {when}
      </span>
      {onOpen ? (
        <Icon
          icon={ArrowRight01Icon}
          size={16}
          tone="secondary"
          className="col-start-3 row-span-2 row-start-1 lg:col-start-5"
        />
      ) : null}
    </span>
  );
  if (!onOpen) return row;
  return (
    <button
      type="button"
      id={buttonId}
      onClick={onOpen}
      className="block w-full rounded-sm transition-colors hover:bg-surface-hover/50 focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
    >
      {row}
    </button>
  );
}
