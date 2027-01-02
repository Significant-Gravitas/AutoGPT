import { useState } from "react";

import { DateTimeInput } from "@/components/atoms/DateTimeInput/DateTimeInput";
import { Text } from "@/components/atoms/Text/Text";
import type { useNewTime } from "@/services/experts/useNewTime";
import type { ReaderTimeZone } from "@/services/experts/useReaderTimeZone";

import { WithTimeZone } from "./WithTimeZone";

interface Props {
  id: string;
  field: ReturnType<typeof useNewTime>["field"];
  zone: ReaderTimeZone;
}

/** The new time of a routine whose single one has passed, on Home and on the
 *  expert's page. */
export function NewTimeField({ id, field, zone }: Props) {
  const [isPicking, setIsPicking] = useState(false);
  if (!field) {
    return (
      <div className="flex flex-col gap-2">
        <Text variant="body" weight="medium">
          New time
        </Text>
        <WithTimeZone zone={zone}>{null}</WithTimeZone>
      </div>
    );
  }
  return (
    <DateTimeInput
      id={id}
      label="New time"
      value={field.value}
      onChange={field.onChange}
      onOpenChange={setIsPicking}
      // Its outline stands a pixel outside, where a drawer cuts it off.
      wrapperClassName="mx-px"
      error={isPicking ? undefined : field.error}
    />
  );
}
