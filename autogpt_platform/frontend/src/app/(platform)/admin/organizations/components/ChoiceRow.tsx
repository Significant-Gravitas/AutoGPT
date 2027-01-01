import { Text } from "@/components/atoms/Text/Text";

interface Props {
  /** The group's name, the same on each of its rows. */
  name: string;
  title: string;
  note: string;
  isChosen: boolean;
  disabled?: boolean;
  onChoose: () => void;
}

/** One answer of several, a row each. */
export function ChoiceRow({
  name,
  title,
  note,
  isChosen,
  disabled,
  onChoose,
}: Props) {
  return (
    <label className="flex cursor-pointer items-start gap-3 rounded-xl border border-border-base bg-surface px-4 py-3 focus-within:ring-1 focus-within:ring-focus has-[:checked]:border-foreground-base">
      <input
        type="radio"
        name={name}
        checked={isChosen}
        disabled={disabled}
        onChange={onChoose}
        className="peer sr-only"
      />
      <span
        aria-hidden="true"
        className="mt-0.5 flex size-4 shrink-0 items-center justify-center rounded-full border border-border-strong peer-checked:border-action peer-checked:bg-action"
      >
        {isChosen ? (
          <span className="size-1.5 rounded-full bg-surface" />
        ) : null}
      </span>
      <span className="flex min-w-0 flex-1 flex-col">
        <Text variant="body" as="span" weight="medium" className="break-words">
          {title}
        </Text>
        <Text variant="small" as="span" tone="muted">
          {note}
        </Text>
      </span>
    </label>
  );
}
