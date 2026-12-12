"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import {
  ArrowRight01Icon,
  CreditCardIcon,
  InformationCircleIcon,
} from "@hugeicons/core-free-icons";
import { useTrialStatus } from "@/services/trials/useTrialStatus";
import { useId } from "react";
import { TaskGroup } from "../helpers";
import { WalletCopilotUsage } from "./WalletCopilotUsage";
import { WalletEarnCredits } from "./WalletEarnCredits";
import { WalletTrialNote } from "./WalletTrialNote";

interface Props {
  groups: TaskGroup[];
  completedSteps: string[] | undefined;
  heldRewards: string[] | undefined;
  formattedCredits: string;
  trialNoteID: string;
  onAddCredits: () => void;
  onOpenExplainer: () => void;
  onNavigate: () => void;
}

export function WalletCompactPanel({
  groups,
  completedSteps,
  heldRewards,
  formattedCredits,
  trialNoteID,
  onAddCredits,
  onOpenExplainer,
  onNavigate,
}: Props) {
  const { isPaymentEnabled } = usePlatformPayment();
  const creditsHeadingID = useId();
  const { data: trial } = useTrialStatus();

  return (
    <div className="flex flex-col">
      <WalletTrialNote id={trialNoteID} trial={trial} />
      <div className="px-5 py-4">
        <WalletCopilotUsage />
      </div>
      <section
        aria-labelledby={creditsHeadingID}
        className="mx-5 flex flex-col gap-4 border-t border-separator py-4"
      >
        <div className="flex items-baseline justify-between gap-3">
          <Text
            as="h2"
            id={creditsHeadingID}
            variant="large"
            weight="medium"
            tone="primary"
          >
            Automation credits
          </Text>
          <Text variant="large" weight="semibold" tone="primary" tabular>
            {formattedCredits}
          </Text>
        </div>
        {isPaymentEnabled && (
          <Button
            type="button"
            variant="secondary"
            size="small"
            leadingIcon={CreditCardIcon}
            onClick={onAddCredits}
            className="w-full"
          >
            Add credits
          </Button>
        )}
      </section>
      <WalletEarnCredits
        groups={groups}
        completedSteps={completedSteps}
        heldRewards={heldRewards}
      />
      <div className="sticky bottom-0 flex items-center justify-between gap-2 border-t border-separator bg-surface px-3 py-2">
        <Button
          type="button"
          variant="ghost"
          size="xs"
          shape="sharp"
          leadingIcon={InformationCircleIcon}
          onClick={onOpenExplainer}
        >
          How it works
        </Button>
        <Button
          as="NextLink"
          href="/settings/billing"
          variant="ghost"
          size="xs"
          shape="sharp"
          rightIcon={<Icon icon={ArrowRight01Icon} size={14} aria-hidden />}
          onClick={onNavigate}
        >
          Billing settings
        </Button>
      </div>
    </div>
  );
}
