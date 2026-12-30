import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

const DOTS = {
  needs: "bg-orange",
  waiting: "border border-border-strong",
  active: "bg-success",
  ended: "bg-border-strong",
} as const;

interface Props {
  kind: keyof typeof DOTS;
  children: string;
}

export function StateWord({ kind, children }: Props) {
  const needsStaff = kind === "needs";

  return (
    <span className="inline-flex max-w-full items-center gap-1.5">
      <span
        aria-hidden="true"
        className={cn("size-2 shrink-0 rounded-full", DOTS[kind])}
      />
      <Text
        variant="body"
        as="span"
        weight={needsStaff ? "medium" : undefined}
        tone={needsStaff ? undefined : "secondary"}
        className="truncate"
      >
        {children}
      </Text>
    </span>
  );
}
