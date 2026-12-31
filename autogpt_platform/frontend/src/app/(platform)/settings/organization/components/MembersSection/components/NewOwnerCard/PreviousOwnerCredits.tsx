import {
  Tick02Icon,
  ViewIcon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";

import { wordsFor } from "../../helpers";
import { useSaveRole } from "../../useSaveRole";
import { IconRow } from "../IconRow";

interface Props {
  orgId: string;
  member: OrgMemberResponse;
}

export function PreviousOwnerCredits({ orgId, member }: Props) {
  const { isSaving, saveRole } = useSaveRole({ orgId, member });
  const { They, them, verb } = wordsFor(member);

  if (member.is_billing_manager)
    return (
      <IconRow
        icon={ViewIcon}
        title={`${They} ${verb("is", "are")} a billing manager too`}
      >
        <Icon icon={Tick02Icon} size={16} tone="success" />
      </IconRow>
    );
  return (
    <IconRow
      icon={ViewOffSlashIcon}
      title={`${They} can't see the credits any more`}
      button={
        <Button
          variant="secondary"
          size="small"
          loading={isSaving}
          onClick={() =>
            saveRole(member.is_admin ? "admin_billing" : "billing_manager")
          }
        >
          Make {them} a billing manager too
        </Button>
      }
    />
  );
}
