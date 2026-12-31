import type { ReactNode } from "react";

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
  end?: ReactNode;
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
  end,
}: Props) {
  return (
    <div className="grid w-full grid-cols-[2rem_minmax(0,1fr)_auto] items-center gap-x-3 py-2 text-left lg:grid-cols-[2rem_minmax(0,1fr)_13.25rem_8.75rem_4.5rem]">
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
      <span className="col-start-3 row-span-2 row-start-1 flex justify-end lg:col-start-5">
        {end}
      </span>
    </div>
  );
}
