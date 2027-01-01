"use client";
import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { motion, useReducedMotion } from "framer-motion";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { PublishAgentModal } from "@/components/contextual/PublishAgentModal/PublishAgentModal";
import type { PublishState } from "@/components/contextual/PublishAgentModal/usePublishAgentModal";
import type { StoreSubmission } from "@/app/api/__generated__/models/storeSubmission";

import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { duration, ease } from "@/components/styles/motion";

interface Props {
  publishState: PublishState;
  onPublishStateChange: (state: PublishState) => void;
  onOpenSubmit: () => void;
  onRequestEdit?: (submission: StoreSubmission) => void;
}

export function DashboardHeader({
  publishState,
  onPublishStateChange,
  onOpenSubmit,
  onRequestEdit,
}: Props) {
  const reduceMotion = useReducedMotion();
  const { offReason } = useOrgWork();

  return (
    <motion.header
      initial={reduceMotion ? false : { opacity: 0, y: 8 }}
      animate={reduceMotion ? undefined : { opacity: 1, y: 0 }}
      transition={
        reduceMotion
          ? undefined
          : { duration: duration.slow, ease: ease.emphasized }
      }
      className="flex flex-col gap-5 pr-1 pb-2 pl-4 md:flex-row md:items-end md:justify-between"
    >
      <div className="flex min-w-0 flex-col">
        <Text variant="h4" as="h1">
          Creator dashboard
        </Text>
        <Text variant="body" tone="body" className="mt-3 max-w-[640px]">
          Track your store submissions, see how they perform, and ship updates
          for the workflows you publish.
        </Text>
      </div>

      {offReason ? (
        <WorkButton
          offReason={offReason}
          size="large"
          leadingIcon={PlusSignIcon}
        >
          Submit workflow
        </WorkButton>
      ) : null}
      {/* Kept while the button is off: an entry is read in it too. */}
      <PublishAgentModal
        targetState={publishState}
        onStateChange={onPublishStateChange}
        onRequestEdit={offReason ? undefined : onRequestEdit}
        showTrigger={offReason === null}
        trigger={
          <Button
            data-testid="submit-agent-button"
            size="large"
            onClick={onOpenSubmit}
            leftIcon={<Icon icon={PlusSignIcon} size={18} />}
          >
            Submit workflow
          </Button>
        }
      />
    </motion.header>
  );
}
