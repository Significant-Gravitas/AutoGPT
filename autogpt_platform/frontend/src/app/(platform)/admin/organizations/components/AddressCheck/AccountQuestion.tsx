import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  disabled?: boolean;
  /** Where something else than a save waits for the answer. */
  nothingYet?: string;
  onConfirm: () => void;
  /** Left out where the address is settled already. */
  onChangeAddress?: () => void;
}

export function AccountQuestion({
  disabled,
  nothingYet = "Nothing is saved yet.",
  onConfirm,
  onChangeAddress,
}: Props) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-col gap-1">
        <Text variant="large" weight="medium" as="h4">
          {"Is this the buyer's account?"}
        </Text>
        <Text variant="body" tone="secondary">
          {`If it isn't, their plan and credits go to someone else. ${nothingYet}`}
        </Text>
      </div>
      <div className="flex flex-wrap gap-2">
        <Button
          type="button"
          variant="secondary"
          size="small"
          disabled={disabled}
          onClick={onConfirm}
        >
          {"Yes, it's theirs"}
        </Button>
        {onChangeAddress ? (
          <Button
            type="button"
            size="small"
            disabled={disabled}
            onClick={onChangeAddress}
          >
            Change the address
          </Button>
        ) : null}
      </div>
    </div>
  );
}
