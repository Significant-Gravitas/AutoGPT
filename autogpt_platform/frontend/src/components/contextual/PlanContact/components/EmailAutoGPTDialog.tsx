import { useState } from "react";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { hasNoPlan } from "@/services/org-team/plan-status";

import {
  emailNote,
  emailTitle,
  needOptions,
  writeToAutoGPT,
  type Amounts,
  type CreditsLeft,
  type EmailNeed,
  type EmailTopic,
  type LinkedEmail,
} from "../autogpt-message";
import { ChoicePills } from "./ChoicePills";
import { MessageActions } from "./MessageActions";
import { MessagePreview } from "./MessagePreview";

interface Props {
  // Null while it is closed.
  need: LinkedEmail | null;
  seatCount: number | null;
  plan: OrgPlanResponse;
  orgName: string;
  memberCount: number;
  sender: OrgMemberResponse | null;
  credits: CreditsLeft | null;
  canSeeBalance: boolean;
  /** Opened on the page that shows the plan's numbers. */
  isOnBilling?: boolean;
  onNeedChange: (need: EmailNeed) => void;
  onClose: () => void;
}

export function EmailAutoGPTDialog({ need, onClose, ...writer }: Props) {
  // Kept while the dialog closes, so its words don't change on the way out.
  const [shownNeed, setShownNeed] = useState<LinkedEmail>(need ?? "seats");
  if (need && need !== shownNeed) setShownNeed(need);
  const topic =
    hasNoPlan(writer.plan) && shownNeed !== "delete" ? "setup" : shownNeed;

  return (
    <Dialog
      title={emailTitle(topic, writer.orgName)}
      styling={{ maxWidth: "34rem" }}
      controlled={{
        isOpen: need !== null,
        set: (isOpen) => {
          if (!isOpen) onClose();
        },
      }}
    >
      <Dialog.Content>
        <WrittenEmail topic={topic} {...writer} />
      </Dialog.Content>
    </Dialog>
  );
}

type WrittenEmailProps = Omit<Props, "need" | "onClose"> & {
  topic: EmailTopic;
};

function WrittenEmail({
  topic,
  seatCount,
  plan,
  orgName,
  memberCount,
  sender,
  credits,
  canSeeBalance,
  isOnBilling = false,
  onNeedChange,
}: WrittenEmailProps) {
  const [amounts, setAmounts] = useState<Amounts>({
    seats: String(seatCount ?? 5),
    credits: "$1,000",
    people: String(Math.max(5, memberCount)),
  });
  const message = writeToAutoGPT({
    topic,
    plan,
    orgName,
    sender,
    credits,
    amounts,
  });
  const field = AMOUNT_FIELDS[topic];

  return (
    <>
      <div className="flex flex-col gap-4">
        {topic === "setup" || topic === "delete" ? null : (
          <ChoicePills
            label="What do you need?"
            name="email-need"
            options={needOptions(canSeeBalance)}
            value={topic}
            onChange={onNeedChange}
          />
        )}
        <MessagePreview
          message={message}
          amount={
            field && {
              label: field.label,
              value: amounts[field.key],
              onChange: (value) =>
                setAmounts((current) => ({ ...current, [field.key]: value })),
            }
          }
        />
        <Text variant="small" tone="secondary">
          {emailNote({ topic, plan, orgName, isOnBilling })}
        </Text>
      </div>
      <MessageActions message={message} />
    </>
  );
}

const AMOUNT_FIELDS: Partial<
  Record<EmailTopic, { key: keyof Amounts; label: string }>
> = {
  seats: { key: "seats", label: "Seats" },
  credits: { key: "credits", label: "Credits" },
  setup: { key: "people", label: "People" },
};
