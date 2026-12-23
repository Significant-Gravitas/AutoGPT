import type { ExistingAccount } from "@/app/api/__generated__/models/existingAccount";
import { Button } from "@/components/atoms/Button/Button";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { describeAccount } from "../helpers";

interface Props {
  account: ExistingAccount;
  isSaving: boolean;
  onConfirm: (accountID: string) => void;
}

export function AccountConfirmation({ account, isSaving, onConfirm }: Props) {
  return (
    <Alert variant="warning">
      <AlertDescription>
        <span className="flex flex-col items-start gap-3">
          <span>
            {
              "This account already exists. Check that it's the customer's before you set it up."
            }
          </span>
          <span>{describeAccount(account)}</span>
          <Button
            type="button"
            variant="secondary"
            size="small"
            disabled={isSaving}
            onClick={() => onConfirm(account.id)}
          >
            {"It's the customer's account"}
          </Button>
        </span>
      </AlertDescription>
    </Alert>
  );
}
