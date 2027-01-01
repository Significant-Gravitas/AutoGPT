import { type ReactNode, useEffect, useRef } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import type { ReaderTimeZone } from "@/services/experts/useReaderTimeZone";

interface Props {
  zone: ReaderTimeZone;
  children: ReactNode;
}

/** Controls that set a time, once it is known in which time zone: 9:00 typed
 *  before that would become another hour. Somebody who has set none gets the
 *  browser's first. */
export function WithTimeZone({ zone, children }: Props) {
  const { isUnset, settle } = zone;
  const settleRef = useRef(settle);
  useEffect(() => {
    settleRef.current = settle;
  });
  useEffect(() => {
    if (isUnset) settleRef.current();
  }, [isUnset]);

  if (zone.known !== null) return children;
  if (!zone.isError) return <Skeleton className="h-11 w-full" />;
  return (
    <div role="alert" className="flex flex-wrap items-center gap-3">
      <Text variant="body" tone="secondary">
        Couldn&apos;t load your time zone, so no time can be set.
      </Text>
      <Button
        type="button"
        variant="secondary"
        size="small"
        onClick={zone.retry}
      >
        Try again
      </Button>
    </div>
  );
}
