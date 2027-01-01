import type { ReactNode } from "react";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  reason: string;
  details: string[];
}

export function CardReason({ reason, details }: Props) {
  return (
    <div className="-mt-1 flex flex-col gap-1">
      {[reason, ...details].map((line, index) => (
        <CardLine key={`${index}-${line}`}>{line}</CardLine>
      ))}
    </div>
  );
}

export function CardLine({ children }: { children: ReactNode }) {
  return (
    <Text variant="body" leading="5" tone="muted" className="break-words">
      {children}
    </Text>
  );
}
