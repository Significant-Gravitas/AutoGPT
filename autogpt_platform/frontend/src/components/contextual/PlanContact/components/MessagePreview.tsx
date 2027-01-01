import { Text } from "@/components/atoms/Text/Text";

import { isAmountSentence, type Message } from "../message";

interface AmountField {
  label: string;
  value: string;
  onChange: (value: string) => void;
}

interface Props {
  message: Message;
  amount?: AmountField;
}

export function MessagePreview({ message, amount }: Props) {
  return (
    <div className="flex flex-col divide-y divide-separator rounded-xl border border-border-base bg-surface-muted">
      <Line label="To" value={message.to} />
      <Line label="Subject" value={message.subject} />
      <div className="flex flex-col gap-3 px-4 py-3">
        {message.paragraphs.map((paragraph, index) =>
          isAmountSentence(paragraph) ? (
            <Text key={index} variant="body" as="div" className="break-words">
              {paragraph.before}{" "}
              {amount ? (
                <input
                  type="text"
                  inputMode="decimal"
                  autoComplete="off"
                  aria-label={amount.label}
                  value={amount.value}
                  size={Math.max(1, amount.value.length - 1)}
                  onChange={(event) => amount.onChange(event.target.value)}
                  className="mx-0.5 inline-flex h-8 min-w-12 rounded-lg border border-border-strong bg-surface px-2 text-center text-body-lg leading-6 font-medium text-foreground-base focus-visible:ring-1 focus-visible:ring-focus focus-visible:outline-none md:text-body md:leading-5"
                />
              ) : null}{" "}
              {paragraph.after}
            </Text>
          ) : (
            <Text
              key={index}
              variant="body"
              className="min-h-6 break-words whitespace-pre-line"
            >
              {paragraph}
            </Text>
          ),
        )}
      </div>
    </div>
  );
}

function Line({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline gap-3 px-4 py-2.5">
      <Text variant="small" tone="muted" as="span" className="w-14 shrink-0">
        {label}
      </Text>
      <Text variant="body" as="span" className="min-w-0 break-words">
        {value}
      </Text>
    </div>
  );
}
