import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { UserCircleIcon } from "@hugeicons/core-free-icons";

interface Props {
  email: string;
  isSwitching: boolean;
  disabled: boolean;
  onSwitchAccount: () => void;
}

// A box of the page's own, apart from the app's name and description, which an
// app that registered itself can word as it likes.
export function SignedInAccount({
  email,
  isSwitching,
  disabled,
  onSwitchAccount,
}: Props) {
  return (
    <div className="flex w-full items-start gap-3 rounded-lg border border-border-base bg-surface-muted px-4 py-3">
      <Icon
        icon={UserCircleIcon}
        size={20}
        tone="secondary"
        className="mt-0.5 shrink-0"
        aria-hidden="true"
      />
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        <Text variant="small" tone="secondary">
          Signed in as{" "}
          <Text
            as="span"
            variant="body"
            weight="medium"
            className="block break-words"
          >
            {email}
          </Text>
        </Text>
        <Button
          variant="link"
          size="inline"
          tone="secondary"
          loading={isSwitching}
          disabled={disabled}
          onClick={onSwitchAccount}
          className="self-start"
        >
          Not you? Switch account
        </Button>
      </div>
    </div>
  );
}
