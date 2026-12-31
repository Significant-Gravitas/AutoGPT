import { ArrowDown01Icon } from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";

import { listedLabel } from "../owner-message";

interface Props {
  people: OrgMemberResponse[];
  onChoose: (userID: string) => void;
  onCloseAutoFocus: (event: Event) => void;
}

export function OtherRecipients({ people, onChoose, onCloseAutoFocus }: Props) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          variant="link-quiet"
          size="inline"
          tone="secondary"
          className="mx-2 h-9"
          rightIcon={<Icon icon={ArrowDown01Icon} size={16} />}
        >
          and {people.length} {people.length === 1 ? "other" : "others"}
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="start"
        className="max-h-[min(18rem,var(--radix-dropdown-menu-content-available-height))] max-w-[calc(100vw-2rem)] overflow-y-auto"
        onCloseAutoFocus={onCloseAutoFocus}
      >
        {people.map((member) => (
          <DropdownMenuItem
            key={member.user_id}
            onSelect={() => onChoose(member.user_id)}
          >
            <span className="min-w-0 break-words">{listedLabel(member)}</span>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
