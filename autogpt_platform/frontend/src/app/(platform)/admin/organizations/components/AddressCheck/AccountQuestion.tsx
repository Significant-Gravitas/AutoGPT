import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  disabled?: boolean;
  onConfirm: () => void;
}

export function AccountQuestion({ disabled, onConfirm }: Props) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-col gap-1">
        <Text variant="large" weight="medium" as="h4">
          {"Is this the buyer's account?"}
        </Text>
        <Text variant="body" tone="secondary">
          {
            "If it isn't, their plan and credits go to someone else. Nothing is saved yet."
          }
        </Text>
      </div>
      <div>
        <Button
          type="button"
          variant="secondary"
          size="small"
          disabled={disabled}
          onClick={onConfirm}
        >
          {"Yes, it's theirs"}
        </Button>
      </div>
    </div>
  );
}
