import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { UserCircleIcon } from "@hugeicons/core-free-icons";

interface Props {
  email: string;
  isLoggingOut: boolean;
  disabled: boolean;
  onLogOut: () => void;
}

export function SignedInAccount({
  email,
  isLoggingOut,
  disabled,
  onLogOut,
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
          loading={isLoggingOut}
          disabled={disabled || isLoggingOut}
          onClick={onLogOut}
          className="self-start"
        >
          Not you? Log out
        </Button>
      </div>
    </div>
  );
}
