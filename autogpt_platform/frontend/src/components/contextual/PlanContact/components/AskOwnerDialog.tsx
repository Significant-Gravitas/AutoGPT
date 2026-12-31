import { useState } from "react";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { hasNoPlan, hasPlanEnded } from "@/services/org-team/plan-status";

import { askTitle, writeToOwner } from "../owner-message";
import { MessageActions } from "./MessageActions";
import { MessagePreview } from "./MessagePreview";
import { RecipientPills } from "./RecipientPills";

interface Props {
  isOpen: boolean;
  plan: OrgPlanResponse;
  orgName: string;
  recipients: OrgMemberResponse[];
  sender: OrgMemberResponse | null;
  onClose: () => void;
}

export function AskOwnerDialog({
  isOpen,
  plan,
  orgName,
  recipients,
  sender,
  onClose,
}: Props) {
  const [recipientID, setRecipientID] = useState(recipients[0].user_id);
  const recipient =
    recipients.find((member) => member.user_id === recipientID) ??
    recipients[0];
  const message = writeToOwner({ plan, orgName, recipient, sender });

  return (
    <Dialog
      title={askTitle(plan, orgName, recipient)}
      styling={{ maxWidth: "34rem" }}
      controlled={{
        isOpen,
        set: (open) => {
          if (!open) onClose();
        },
      }}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-4">
          {recipients.length > 1 ? (
            <RecipientPills
              recipients={recipients}
              value={recipient.user_id}
              onChange={setRecipientID}
            />
          ) : null}
          <MessagePreview message={message} />
          {hasNoPlan(plan) || hasPlanEnded(plan) ? null : (
            <Text variant="small" tone="secondary">
              Add your question before you send it.
            </Text>
          )}
        </div>
        <MessageActions message={message} />
      </Dialog.Content>
    </Dialog>
  );
}
