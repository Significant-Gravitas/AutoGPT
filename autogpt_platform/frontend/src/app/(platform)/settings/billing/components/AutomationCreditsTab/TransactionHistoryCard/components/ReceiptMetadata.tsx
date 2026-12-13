import { ArrowUpRight01Icon } from "@hugeicons/core-free-icons";
import type { TransactionHistoryView } from "@/app/api/__generated__/models/transactionHistoryView";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  formatActivityDate,
  isSomeoneElses,
  statusLabel,
  taskHref,
  type Transaction,
} from "../helpers";

type Props = { transaction: Transaction; view: TransactionHistoryView };

const WITHHELD_NOTE =
  "Only the person who ran it, their team's admins, and the owner and admins see what it was for";

export function ReceiptMetadata({ transaction, view }: Props) {
  const started = formatActivityDate(transaction.execution_started_at);
  const posted = formatActivityDate(transaction.transaction_time);
  const cutoff = formatActivityDate(transaction.receipt_as_of);
  return (
    <div className="mt-4 flex flex-wrap items-end justify-between gap-4 border-t border-border-base pt-4">
      <div className="flex flex-wrap gap-x-6 gap-y-3">
        {transaction.execution_status && (
          <div className="flex flex-col items-start gap-1">
            <Text variant="small" tone="secondary">
              Run status
            </Text>
            <Badge
              variant={
                transaction.execution_status === "COMPLETED"
                  ? "success"
                  : transaction.execution_status === "FAILED"
                    ? "error"
                    : "info"
              }
              size="small"
            >
              {statusLabel(transaction.execution_status)}
            </Badge>
          </div>
        )}
        {transaction.execution_started_at && (
          <MetadataField
            label="Started"
            value={`${started.date} · ${started.time}`}
            title={started.full}
          />
        )}
        {transaction.execution_graph_version != null && (
          <MetadataField
            label="Version"
            value={`v${transaction.execution_graph_version}`}
          />
        )}
        <MetadataField
          label="Last activity"
          value={`${posted.date} · ${posted.time}`}
          title={posted.full}
        />
        {transaction.receipt_as_of && (
          <MetadataField
            label="Credits as of"
            value={`${cutoff.date} · ${cutoff.time}`}
            title={cutoff.full}
          />
        )}
      </div>
      <ReceiptDestination transaction={transaction} view={view} />
    </div>
  );
}

function MetadataField({
  label,
  value,
  title,
}: {
  label: string;
  value: string;
  title?: string;
}) {
  return (
    <div className="flex flex-col gap-1">
      <Text variant="small" tone="secondary">
        {label}
      </Text>
      <Text variant="small" title={title}>
        {value}
      </Text>
    </div>
  );
}

function ReceiptDestination({ transaction, view }: Props) {
  const href = taskHref(transaction);
  const conversationHref = transaction.conversation_id
    ? `/copilot?sessionId=${encodeURIComponent(transaction.conversation_id)}`
    : null;
  if (href || conversationHref) {
    return (
      <Button
        as="NextLink"
        href={href || conversationHref || ""}
        variant="secondary"
        size="small"
        className="min-h-11 min-w-0"
        rightIcon={<Icon icon={ArrowUpRight01Icon} size={16} />}
      >
        {href ? "View task" : "View conversation"}
      </Button>
    );
  }
  if (transaction.details_hidden)
    return (
      <Text variant="small" tone="secondary">
        {WITHHELD_NOTE}
      </Text>
    );
  // Only a usage charge was a run or a conversation. A receipt for credits
  // added, granted or refunded gets no note about opening one, whoever
  // started it.
  if (transaction.transaction_type !== "USAGE") return null;
  // A billing manager's own usage charge: their role opens none of the
  // organization's workflows, runs or conversations.
  if (view === "billing")
    return (
      <Text variant="small" tone="secondary">
        {transaction.activity_type === "copilot_tools"
          ? "Your billing role doesn't open conversations"
          : "Your billing role doesn't open workflows or runs"}
      </Text>
    );
  if (isSomeoneElses(transaction))
    return (
      <Text variant="small" tone="secondary">
        {transaction.activity_type === "copilot_tools"
          ? "Only its owner can open the conversation"
          : "Only the person who ran it can open the run"}
      </Text>
    );
  if (transaction.activity_type === "agent_run") {
    const label = transaction.library_agent_id
      ? "Run unavailable"
      : transaction.execution_available
        ? "Not in your library"
        : "Workflow and run unavailable";
    return (
      <Text variant="small" tone="secondary">
        {label}
      </Text>
    );
  }
  if (transaction.activity_type === "copilot_tools")
    return (
      <Text variant="small" tone="secondary">
        Conversation unavailable
      </Text>
    );
  return null;
}
