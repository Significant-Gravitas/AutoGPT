import { Alert02Icon, ArrowRight01Icon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { ServiceLogos } from "./ServiceLogos";

interface Props {
  title: string;
  providers: string[];
  // "Needs Google", and who can help with it. Null when nothing is missing.
  needs: string | null;
  canChoose: boolean;
  onOpen: () => void;
}

/** Under an expert's job: what it works with and what it still needs. Opens
 *  the whole list. */
export function UsesAndNeeds({
  title,
  providers,
  needs,
  canChoose,
  onOpen,
}: Props) {
  const isUrgent = needs !== null && canChoose;
  const words = needs ?? (providers.length === 0 ? "No connections yet" : null);
  // The arrow stays with the last word.
  const cut = (words?.lastIndexOf(" ") ?? -1) + 1;
  const arrow = (
    <Icon
      icon={ArrowRight01Icon}
      size={14}
      className="ml-0.5 inline align-text-bottom"
    />
  );

  return (
    <button
      type="button"
      title={title}
      onClick={onOpen}
      className="relative mt-1.5 flex w-fit max-w-full cursor-pointer flex-wrap items-center gap-x-2 gap-y-1 rounded-md text-left text-foreground-secondary hover:text-foreground-base focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
    >
      <ServiceLogos providers={providers} />
      {words ? (
        <span className="flex min-w-0 items-start gap-1">
          {isUrgent ? (
            <Icon
              icon={Alert02Icon}
              size={14}
              tone="warning-strong"
              className="mt-0.5 shrink-0"
            />
          ) : null}
          <Text
            as="span"
            variant="small"
            weight={isUrgent || !needs ? "medium" : "normal"}
            tone={isUrgent ? "warning-strong" : "inherit"}
          >
            {words.slice(0, cut)}
            <span className="whitespace-nowrap">
              {words.slice(cut)}
              {arrow}
            </span>
          </Text>
        </span>
      ) : (
        <>
          <span className="sr-only">{title}</span>
          {arrow}
        </>
      )}
    </button>
  );
}
