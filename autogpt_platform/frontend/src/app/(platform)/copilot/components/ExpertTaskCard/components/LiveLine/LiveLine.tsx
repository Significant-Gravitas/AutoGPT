import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  text: string;
  tone: "working" | "waiting";
  /** No turn runs, so the dot does not pulse. */
  still?: boolean;
}

/** Where things stand right now, e.g. "Reading the 8 requests". The dot
 *  pulses only while a turn runs and motion is welcome. */
export function LiveLine({ text, tone, still = false }: Props) {
  return (
    <div className="flex items-start gap-2" data-testid="expert-task-line">
      <span
        aria-hidden="true"
        className={cn(
          "mt-2 size-2 shrink-0 rounded-full",
          !still && "motion-safe:animate-pulse",
          tone === "working" ? "bg-info" : "bg-warning",
        )}
      />
      <Text
        variant="body-md"
        weight="medium"
        tone="primary"
        className="min-w-0 flex-1 break-words"
      >
        {text}
      </Text>
    </div>
  );
}
