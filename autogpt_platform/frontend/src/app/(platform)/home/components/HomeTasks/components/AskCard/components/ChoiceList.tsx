import { ArrowRight01Icon, Loading03Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskChoice } from "../../../types";

interface Props {
  choices: HomeTaskChoice[];
  onChoose: (choice: HomeTaskChoice) => void;
  /** Each choice's DOM id, so a pick that did not land can give focus back. */
  idOf: (choice: HomeTaskChoice) => string;
  /** The choice whose answer is on its way. */
  busyId?: string | null;
  disabled?: boolean;
}

/** A question's options; picking one answers the card. */
export function ChoiceList({
  choices,
  onChoose,
  idOf,
  busyId = null,
  disabled = false,
}: Props) {
  return (
    <div className="mt-3.5 flex flex-col gap-2">
      {choices.map((choice) => {
        const isBusy = busyId === choice.id;
        return (
          <button
            key={choice.id}
            id={idOf(choice)}
            type="button"
            disabled={disabled}
            aria-busy={isBusy || undefined}
            onClick={() => onChoose(choice)}
            className="flex min-h-12 items-center gap-2.5 rounded-2xl border border-border-base bg-surface py-3 pr-3 pl-4 text-left transition-colors duration-fast hover:border-border-strong hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50 motion-reduce:transition-none"
          >
            <Text
              as="span"
              variant="body-md"
              tone="primary"
              className="min-w-0 flex-1 break-words"
            >
              {choice.label}
            </Text>
            <Icon
              icon={isBusy ? Loading03Icon : ArrowRight01Icon}
              spin={isBusy}
              size={16}
              tone="subtle"
              aria-hidden
            />
          </button>
        );
      })}
    </div>
  );
}
