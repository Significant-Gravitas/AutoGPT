import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  email: string | null;
  onSwitchAccount: () => void;
}

export function SignedInAs({ email, onSwitchAccount }: Props) {
  if (!email) return null;
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-t border-separator pt-4">
      <Text variant="small" tone="secondary" className="min-w-0 truncate">
        Signed in as {email}
      </Text>
      <Button
        variant="link-quiet"
        size="inline-xs"
        tone="secondary"
        onClick={onSwitchAccount}
      >
        Not you? Sign out
      </Button>
    </div>
  );
}
