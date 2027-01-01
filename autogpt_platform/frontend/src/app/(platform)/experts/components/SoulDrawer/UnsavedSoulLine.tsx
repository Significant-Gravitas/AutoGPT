import { Text } from "@/components/atoms/Text/Text";
import { Button } from "@/components/atoms/Button/Button";

interface Props {
  expertName: string;
  onBack: () => void;
}

/** At the top of the chat, while the Soul has text that isn't saved. */
export function UnsavedSoulLine({ expertName, onBack }: Props) {
  return (
    <div
      role="status"
      className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-1 border-b border-border-base bg-warning-surface px-4 py-2.5"
    >
      <Text variant="small" tone="body" className="min-w-0 flex-1">
        Your changes to {expertName}&apos;s Soul aren&apos;t saved, so they
        don&apos;t shape these replies yet.
      </Text>
      <Button variant="link" size="inline-xs" onClick={onBack}>
        Back to the Soul
      </Button>
    </div>
  );
}
