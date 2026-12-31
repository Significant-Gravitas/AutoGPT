import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";

import { recipientLabel } from "../owner-message";
import { ChoicePills } from "./ChoicePills";

const PILLS = 5;

interface Props {
  recipients: OrgMemberResponse[];
  value: string;
  onChange: (userID: string) => void;
}

// Whom to send it to. In a large organization the rest are in a menu, and the
// one picked there becomes a pill of their own.
export function RecipientPills({ recipients, value, onChange }: Props) {
  const [pickedID, setPickedID] = useState<string | null>(null);
  const shown = recipients.filter(
    (member, index) => index < PILLS || member.user_id === pickedID,
  );
  const others = recipients.filter((member) => !shown.includes(member));

  function pick(userID: string) {
    setPickedID(userID);
    onChange(userID);
  }

  return (
    <ChoicePills
      label="Send it to"
      name="ask-recipient"
      options={shown.map((member) => ({
        value: member.user_id,
        label: recipientLabel(member),
      }))}
      value={value}
      onChange={onChange}
    >
      {others.length > 0 ? (
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button
              variant="ghost"
              size="small"
              rightIcon={<Icon icon={ArrowDown01Icon} size={16} />}
            >
              {others.length === 1
                ? "and 1 other"
                : `and ${others.length} others`}
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent
            align="start"
            className="max-h-72 overflow-y-auto"
          >
            {others.map((member) => (
              <DropdownMenuItem
                key={member.user_id}
                onSelect={() => pick(member.user_id)}
              >
                {recipientLabel(member)}
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      ) : null}
    </ChoicePills>
  );
}
