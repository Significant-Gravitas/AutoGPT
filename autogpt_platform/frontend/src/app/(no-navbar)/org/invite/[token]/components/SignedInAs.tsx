import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  email: string | null;
  onSwitchAccount: () => void;
}

export function SignedInAs({ email, onSwitchAccount }: Props) {
  if (!email) return null;
  return (
    <div className="flex w-full flex-wrap items-center justify-between gap-2">
      <Text variant="small" tone="muted">
        Signed in as {email}
      </Text>
      <Button variant="link-quiet" size="inline" onClick={onSwitchAccount}>
        Not you? Sign out
      </Button>
    </div>
  );
}
