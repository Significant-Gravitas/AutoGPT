import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  label: string;
  value: string;
  /** A small sentence under the fact that says what it means. */
  note?: string;
  /** Text that staff wrote, with its line breaks. */
  keepsLines?: boolean;
}

/** One fact of a read-back. It goes in a `dl`. */
export function FactLine({ label, value, note, keepsLines = false }: Props) {
  return (
    <div className="flex items-baseline gap-4 py-2.5">
      <Text
        variant="small"
        as="dt"
        tone="muted"
        className="w-20 shrink-0 md:w-28"
      >
        {label}
      </Text>
      <dd className="flex min-w-0 flex-1 flex-col">
        <Text
          variant="body"
          as="span"
          weight="medium"
          className={cn("break-words", keepsLines && "whitespace-pre-line")}
        >
          {value}
        </Text>
        {note ? (
          <Text variant="small" as="span" tone="muted" className="break-words">
            {note}
          </Text>
        ) : null}
      </dd>
    </div>
  );
}
