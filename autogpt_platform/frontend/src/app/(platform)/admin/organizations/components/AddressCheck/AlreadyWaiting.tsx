import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Button } from "@/components/atoms/Button/Button";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";

interface Props {
  setup: PendingCustomerSetup;
  /** Opens the setup that waits for the address already. */
  onShow?: (setupID: string) => void;
}

export function AlreadyWaiting({ setup, onShow }: Props) {
  return (
    <Alert variant="error">
      <AlertDescription>
        {
          "A setup for this address is already waiting. Change that one instead. "
        }
        {onShow ? (
          <Button
            type="button"
            variant="link"
            size="inline"
            onClick={() => onShow(setup.id)}
          >
            Show that setup
          </Button>
        ) : null}
      </AlertDescription>
    </Alert>
  );
}
