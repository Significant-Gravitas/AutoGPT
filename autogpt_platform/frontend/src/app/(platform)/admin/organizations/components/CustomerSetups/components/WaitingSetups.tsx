import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { formatGrantDate } from "../../../helpers";
import { describeState, describeTerms } from "../helpers";
import { CancelSetupDialog } from "./CancelSetupDialog/CancelSetupDialog";
import { ChangeSetupDialog } from "./ChangeSetupDialog/ChangeSetupDialog";

interface Props {
  setups: PendingCustomerSetup[];
  isLoading: boolean;
  isError: boolean;
  onRetry: () => void;
}

export function WaitingSetups({ setups, isLoading, isError, onRetry }: Props) {
  if (isLoading) return <Skeleton className="h-16 w-full rounded-lg" />;
  if (isError) {
    return (
      <div className="flex items-center justify-between gap-4">
        <Text variant="small" tone="muted">
          {"Couldn't load the setups that are waiting."}
        </Text>
        <Button variant="secondary" size="small" onClick={onRetry}>
          Retry
        </Button>
      </div>
    );
  }
  if (setups.length === 0) {
    return (
      <Text variant="small" tone="muted">
        Nothing is waiting.
      </Text>
    );
  }
  return (
    <ul className="divide-y divide-border-base">
      {setups.map((setup) => (
        <WaitingSetup key={setup.id} setup={setup} />
      ))}
    </ul>
  );
}

function WaitingSetup({ setup }: { setup: PendingCustomerSetup }) {
  const state = describeState(setup);

  return (
    <li
      data-testid="customer-setup"
      className="flex flex-col gap-3 py-4 first:pt-0 last:pb-0 sm:flex-row sm:items-start sm:justify-between"
    >
      <div className="flex min-w-0 flex-col items-start gap-1">
        <Text variant="body" weight="medium" as="h4" className="break-all">
          {setup.email}
        </Text>
        <Badge variant={state.variant} size="small">
          {state.label}
        </Badge>
        <Text variant="small" className="break-words">
          {describeTerms(setup)}
        </Text>
        <Text variant="small" tone="muted">
          {`${state.detail} Saved ${formatGrantDate(setup.created_at)}.`}
        </Text>
      </div>
      <div className="flex shrink-0 gap-2">
        <ChangeSetupDialog setup={setup} />
        <CancelSetupDialog setup={setup} />
      </div>
    </li>
  );
}
