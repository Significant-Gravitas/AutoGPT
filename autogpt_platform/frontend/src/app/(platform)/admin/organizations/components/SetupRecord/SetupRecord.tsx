"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { Copy01Icon } from "@hugeicons/core-free-icons";
import { formatPastDay } from "../../dates";
import {
  describeCredits,
  describeEnd,
  describePlan,
} from "../CustomerSetups/helpers";
import { getBuyerMessage } from "../CustomerSetups/message";
import {
  describeState,
  getSetupName,
  getStateWord,
  type SetupFix,
} from "../CustomerSetups/states";
import { useCopyMessage } from "../CustomerSetups/useCopyMessage";
import { CustomerMark } from "../CustomerMark";
import { CustomerPanel } from "../CustomerPanel";
import { FactLine } from "../FactLine";
import { StateWord } from "../StateWord";

export type SetupAction = "change" | "fix-address" | "cancel";

interface Props {
  setup: PendingCustomerSetup;
  onFix: (fix: SetupFix) => void;
  onAction: (action: SetupAction) => void;
  onClose: () => void;
}

export function SetupRecord({ setup, onFix, onAction, onClose }: Props) {
  const { sentence, fix } = describeState(setup);
  const { user } = useAuth();
  const copyMessage = useCopyMessage();
  const message = getBuyerMessage(setup, user);

  return (
    <CustomerPanel
      title={getSetupName(setup)}
      mark={<CustomerMark />}
      subtitle={
        <Text variant="small" tone="muted" className="break-all">
          {setup.email}
        </Text>
      }
      onClose={onClose}
    >
      <div className="flex flex-col gap-3">
        <StateWord kind={fix ? "needs" : "waiting"}>
          {getStateWord(setup)}
        </StateWord>
        <Text variant="body" tone="secondary" className="break-words">
          {sentence}
        </Text>
        <div className="flex flex-wrap gap-2">
          {fix ? (
            <Button size="small" onClick={() => onFix(fix.kind)}>
              {fix.label}
            </Button>
          ) : null}
          {message ? (
            <Button
              size="small"
              leadingIcon={Copy01Icon}
              onClick={() => void copyMessage(message, setup.email)}
            >
              Copy message
            </Button>
          ) : null}
          {fix ? null : (
            <Button
              variant="secondary"
              size="small"
              onClick={() => onAction("change")}
            >
              Change
            </Button>
          )}
          <div className="flex flex-wrap gap-2">
            {/* A tier that this page doesn't know can't be shown in the receipt. */}
            {setup.tier ? (
              <Button
                variant="ghost"
                size="small"
                tone="quiet"
                onClick={() => onAction("fix-address")}
              >
                Fix the address
              </Button>
            ) : null}
            <Button
              variant="ghost"
              size="small"
              tone="quiet"
              onClick={() => onAction("cancel")}
            >
              Cancel setup
            </Button>
          </div>
        </div>
      </div>
      <dl className="flex flex-col divide-y divide-separator border-y border-separator">
        <FactLine label="Plan" value={describePlan(setup.tier, setup.seats)} />
        <FactLine label="Last day" value={describeEnd(setup.ends_at)} />
        <FactLine
          label="Credits"
          value={describeCredits(setup.credits, setup.credit_reference)}
        />
        {setup.about ? <FactLine label="About" value="Written" /> : null}
        {setup.note ? <FactLine label="Note" value={setup.note} /> : null}
      </dl>
      <Text variant="small" tone="muted">
        {`Saved ${formatPastDay(setup.created_at)}.`}
      </Text>
    </CustomerPanel>
  );
}
