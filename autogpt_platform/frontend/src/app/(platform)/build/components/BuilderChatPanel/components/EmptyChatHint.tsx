import { Text } from "@/components/atoms/Text/Text";

// Shown over an empty chat, under the thread's Otto header, until the first
// message is sent.
export function EmptyChatHint() {
  return (
    <div className="pointer-events-none absolute inset-0 flex items-center justify-center px-6">
      <Text variant="body" leading="5" tone="muted" align="center">
        Ask Otto to build or change this workflow.
      </Text>
    </div>
  );
}
