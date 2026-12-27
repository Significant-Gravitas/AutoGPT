import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  status: string;
  isListening: boolean;
}

// The line under Otto. While the person is heard it shows that Otto is
// listening, stacked over the status it keeps for screen readers: the status
// they hear never changes as the person speaks, and the line keeps its
// height.
export function CallStatusLine({ status, isListening }: Props) {
  return (
    <div className="grid justify-items-center">
      <div
        data-testid="call-status"
        className={cn("col-start-1 row-start-1", isListening && "opacity-0")}
      >
        <Text variant="body" tone="muted" role="status" align="center">
          {status}
        </Text>
      </div>
      {isListening && (
        <div
          aria-hidden="true"
          data-testid="call-listening"
          className="col-start-1 row-start-1 flex items-center gap-2 self-center"
        >
          <span className="size-2 shrink-0 rounded-full bg-brand" />
          <Text variant="body" tone="brand">
            Listening…
          </Text>
        </div>
      )}
    </div>
  );
}
