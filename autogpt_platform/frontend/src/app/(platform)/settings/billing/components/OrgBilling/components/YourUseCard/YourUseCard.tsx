import { ArrowRight01Icon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";

import { AllowanceBar } from "../AllowanceBar";
import { useYourUseCard } from "./useYourUseCard";

interface Props {
  // Off once the plan has ended or was canceled.
  hasAllowance: boolean;
  onOpen: () => void;
}

// The viewer's own use at a glance; the whole card opens their side.
export function YourUseCard({ hasAllowance, onOpen }: Props) {
  const { windows, unlimited, month, isLoading } = useYourUseCard();

  if (isLoading) return <Skeleton className="h-28 w-full rounded-2xl" />;

  return (
    <button
      type="button"
      onClick={onOpen}
      className="flex w-full items-center gap-4 rounded-2xl border border-border-base bg-surface p-5 text-left transition-colors hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none sm:p-6"
    >
      <span className="flex min-w-0 flex-1 flex-col gap-4">
        <Text variant="body" weight="medium" as="span">
          Your use
        </Text>
        <span className="flex flex-col gap-x-8 gap-y-4 md:flex-row">
          {!hasAllowance ? null : unlimited || windows.length === 0 ? (
            <Text variant="body" as="span" className="md:flex-1">
              {unlimited ? "No usage limit" : "Couldn't load your allowance"}
            </Text>
          ) : (
            windows.map((window) => (
              <span key={window.label} className="block md:flex-1">
                <AllowanceBar window={window} />
              </span>
            ))
          )}
          <span className="flex shrink-0 flex-col gap-0.5">
            <Text variant="body" weight="medium" as="span">
              This month
            </Text>
            <Text variant="body" as="span" tabular>
              {month ?? "Couldn't load"}
            </Text>
          </span>
        </span>
      </span>
      <Icon
        icon={ArrowRight01Icon}
        size={16}
        tone="muted"
        className="shrink-0"
      />
    </button>
  );
}
