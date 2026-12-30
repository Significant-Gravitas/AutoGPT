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
  /** Goes on in a second line where there is no room, instead of being cut. */
  isWhole?: boolean;
}

export function StateWord({ kind, children, isWhole = false }: Props) {
  const needsStaff = kind === "needs";

  return (
    <span
      className={cn(
        "inline-flex max-w-full gap-1.5",
        isWhole ? "items-start" : "items-center",
      )}
    >
      <span
        aria-hidden="true"
        className={cn(
          "size-2 shrink-0 rounded-full",
          isWhole && "mt-1.5",
          DOTS[kind],
        )}
      />
      <Text
        variant="body"
        as="span"
        weight={needsStaff ? "medium" : undefined}
        tone={needsStaff ? undefined : "secondary"}
        className={isWhole ? "min-w-0 break-words" : "truncate"}
      >
        {children}
      </Text>
    </span>
  );
}
