import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";
import { SheetTitle } from "@/components/molecules/Sheet/Sheet";

import { PrivateMark } from "./SpendRow";

interface Props {
  tile: ReactNode;
  name: string;
  note?: string;
  isPrivate?: boolean;
  lines: string[];
}

export function PanelHeading({
  tile,
  name,
  note,
  isPrivate = false,
  lines,
}: Props) {
  return (
    <div className="flex items-start gap-3">
      {tile}
      <div className="min-w-0">
        <div className="flex min-w-0 items-baseline gap-2">
          <SheetTitle asChild>
            <div className="min-w-0">
              <Text variant="h5" as="h2" className="truncate">
                {name}
              </Text>
            </div>
          </SheetTitle>
          {isPrivate ? <PrivateMark /> : null}
          {note ? (
            <Text variant="small" tone="muted" as="span" className="shrink-0">
              {note}
            </Text>
          ) : null}
        </div>
        {lines.map((line) => (
          <Text key={line} variant="small" tone="muted">
            {line}
          </Text>
        ))}
      </div>
    </div>
  );
}
