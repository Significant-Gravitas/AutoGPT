import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskStarterView } from "../../types";
import { ExpertFace } from "../ExpertByline/ExpertByline";

interface Props {
  starters: HomeTaskStarterView[];
  onPick: (starter: HomeTaskStarterView) => void;
}

/** The other starters, one row each; picking one puts it in the card. */
export function StarterList({ starters, onPick }: Props) {
  if (!starters.length) return null;
  return (
    <div className="mt-4 @min-[580px]:max-w-[35rem]">
      <Text
        as="h3"
        variant="body-sm"
        weight="medium"
        tone="secondary"
        className="mx-1"
      >
        Or start with
      </Text>
      <ul className="mt-1 flex flex-col divide-y divide-separator">
        {starters.map((starter) => (
          <li key={starter.id}>
            <button
              type="button"
              onClick={() => onPick(starter)}
              className="flex w-full min-w-0 items-center gap-3 rounded-xl px-1 py-3 text-left transition-colors duration-fast hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none motion-reduce:transition-none"
            >
              <ExpertFace expert={starter.expert} size={32} />
              <span className="flex min-w-0 flex-1 flex-col">
                <Text
                  as="span"
                  variant="body-md"
                  weight="medium"
                  tone="primary"
                  className="line-clamp-2 break-words"
                >
                  {starter.title}
                </Text>
                <Text
                  as="span"
                  variant="body-sm"
                  tone="secondary"
                  className="line-clamp-2 break-words"
                >
                  {`${starter.expert.name}, ${starter.expert.role}`}
                </Text>
              </span>
              <Icon
                icon={ArrowRight01Icon}
                size={16}
                tone="subtle"
                aria-hidden
              />
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
