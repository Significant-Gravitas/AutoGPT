import { Alert02Icon, ArrowRight01Icon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { ServiceLogos } from "./ServiceLogos";

interface Props {
  title: string;
  providers: string[];
  // "Needs Google", or null.
  needs: string | null;
  // Who can connect it, for somebody who can't.
  whoCan: string | null;
  canChoose: boolean;
  onOpen: () => void;
}

/** Under an expert's job: what it works with and what it still needs. Opens
 *  the whole list. */
export function UsesAndNeeds({
  title,
  providers,
  needs,
  whoCan,
  canChoose,
  onOpen,
}: Props) {
  return (
    <button
      type="button"
      title={title}
      onClick={onOpen}
      className="mt-1.5 flex w-fit max-w-full cursor-pointer flex-wrap items-center gap-x-2 gap-y-1 rounded-md text-left focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
    >
      <ServiceLogos providers={providers} />
      {needs && canChoose ? (
        <span className="flex items-center gap-1">
          <Icon icon={Alert02Icon} size={14} tone="warning-strong" />
          <Text as="span" variant="small" weight="medium" tone="warning-strong">
            {needs}
            {whoCan ? `. ${whoCan}` : null}{" "}
            <Icon
              icon={ArrowRight01Icon}
              size={14}
              className="inline align-text-bottom"
            />
          </Text>
        </span>
      ) : needs ? (
        <Text as="span" variant="small" tone="secondary">
          {needs}
          {whoCan ? `. ${whoCan}` : null}
        </Text>
      ) : providers.length === 0 ? (
        <span className="underline underline-offset-2">
          <Text as="span" variant="small" weight="medium">
            No connections yet
          </Text>
        </span>
      ) : null}
    </button>
  );
}
