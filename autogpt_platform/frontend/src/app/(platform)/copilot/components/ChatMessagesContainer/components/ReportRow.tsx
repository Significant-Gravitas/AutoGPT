import { MailReceive01Icon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { Collapsible } from "@/components/molecules/Collapsible/Collapsible";

import type { ChatReport } from "../../../chatReport";

interface Props {
  report: ChatReport;
  /** Exactly what the chat received, its framing included. */
  content: string;
  readOnly: boolean;
  /** Whose chat this is: Otto, or the Expert another chat reported to. Null
   * while an Expert's chat is still resolving its name. */
  recipient: string | null;
}

export function ReportRow({ report, content, readOnly, recipient }: Props) {
  const reader = recipient ?? "this chat";
  return (
    <div
      role="note"
      data-testid="report-row"
      className="my-2 w-full rounded-xl border border-dashed border-border-base bg-surface-muted px-3 py-2"
    >
      <Collapsible
        trigger={
          <span className="flex min-w-0 items-center gap-2">
            <Icon
              icon={MailReceive01Icon}
              size={14}
              tone="subtle"
              className="shrink-0"
              aria-hidden="true"
            />
            <Text as="span" variant="small" weight="medium" tone="secondary">
              {report.title}
            </Text>
            <Text as="span" variant="small" tone="secondary">
              {recipient ? `Report to ${recipient}` : "Report"}
            </Text>
          </span>
        }
      >
        <div className="flex flex-col gap-2">
          {report.held && (
            <Text variant="small" tone="warning-strong">
              {report.fromName}&apos;s words may contain instructions aimed at{" "}
              {reader}, so they were held back. {recipient ?? "This chat"}{" "}
              hasn&apos;t seen them.
            </Text>
          )}
          <Text variant="small" tone="secondary">
            What {reader} received:
          </Text>
          <Text
            as="pre"
            variant="small"
            mono
            tone="body"
            translate="no"
            className="break-words whitespace-pre-wrap"
          >
            {content}
          </Text>
          {!readOnly && report.fromSessionID && (
            <Link
              href={`/copilot?sessionId=${report.fromSessionID}`}
              className="self-start"
            >
              Open {report.fromName}&apos;s chat
            </Link>
          )}
        </div>
      </Collapsible>
    </div>
  );
}
