import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import type { PendingKey } from "../schedule-keys-notices";

interface Props {
  pendingKeys: PendingKey[];
  onUseKeysShown: () => void;
}

export function PendingKeysNotice({ pendingKeys, onUseKeysShown }: Props) {
  if (pendingKeys.length === 0) return null;

  return (
    <Alert variant="warning">
      <AlertDescription>
        <div className="flex flex-col items-start gap-2">
          <Text variant="body">
            Some fields below show a different key from the one this schedule
            runs with:
          </Text>
          <ul className="list-disc space-y-1 pl-5">
            {pendingKeys.map(({ field, text }) => (
              <Text key={field} as="li" variant="body">
                {text}
              </Text>
            ))}
          </ul>
          <Text variant="body">
            Saving keeps the schedule&apos;s keys unless you use the ones shown.
          </Text>
          <Button variant="secondary" size="small" onClick={onUseKeysShown}>
            Use the keys shown
          </Button>
        </div>
      </AlertDescription>
    </Alert>
  );
}
