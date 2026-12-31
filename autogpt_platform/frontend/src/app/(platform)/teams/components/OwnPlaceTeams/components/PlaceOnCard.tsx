import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";

interface Props {
  picture: ReactNode;
  name: string;
  line?: string;
  children: ReactNode;
}

/** A row of the card: a picture, a name, a quiet line and what to do. */
export function PlaceOnCard({ picture, name, line, children }: Props) {
  return (
    <li className="flex flex-wrap items-center gap-3 p-4">
      {picture}
      <div className="flex min-w-0 flex-1 basis-40 flex-col">
        <Text variant="body" weight="medium" className="break-words">
          {name}
        </Text>
        {line ? (
          <Text variant="small" tone="secondary">
            {line}
          </Text>
        ) : null}
      </div>
      {children}
    </li>
  );
}
