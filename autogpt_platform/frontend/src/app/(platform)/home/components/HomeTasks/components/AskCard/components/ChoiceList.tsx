import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskChoice } from "../../../types";

interface Props {
  choices: HomeTaskChoice[];
  onChoose: (choice: HomeTaskChoice) => void;
  disabled?: boolean;
}

/** A question's options; picking one answers the card. */
export function ChoiceList({ choices, onChoose, disabled = false }: Props) {
  return (
    <div className="mt-3.5 flex flex-col gap-2">
      {choices.map((choice) => (
        <button
          key={choice.id}
          type="button"
          disabled={disabled}
          onClick={() => onChoose(choice)}
          className="flex min-h-12 items-center gap-2.5 rounded-2xl border border-border-base bg-surface py-3 pr-3 pl-4 text-left transition-colors duration-fast hover:border-border-strong hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50 motion-reduce:transition-none"
        >
          <Text as="span" variant="body-md" tone="primary" className="flex-1">
            {choice.label}
          </Text>
          <Icon icon={ArrowRight01Icon} size={16} tone="subtle" aria-hidden />
        </button>
      ))}
    </div>
  );
}
