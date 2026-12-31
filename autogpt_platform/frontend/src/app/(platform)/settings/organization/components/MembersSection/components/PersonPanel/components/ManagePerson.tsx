"use client";

import { CrownIcon, UserRemove01Icon } from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { theOwner } from "@/components/contextual/PlanContact/message";

import { getRole } from "../../../../../roleAccess";
import { memberRoleLabel, wordsFor } from "../../../helpers";
import { ActionRow } from "../../ActionRow";
import { RoleChoices } from "../../RoleChoices";
import { OWNER_DESCRIPTION } from "../helpers";
import { useManagePerson } from "./useManagePerson";

interface Props {
  org: OrgResponse;
  member: OrgMemberResponse;
  isOwner: boolean;
  ownerName: string | null;
  onRoleSaved: () => void;
  onHandOver: () => void;
  onRemove: () => void;
}

// The owner changes roles and removes anyone; an admin reads the role and
// removes plain members.
export function ManagePerson({
  org,
  member,
  isOwner,
  ownerName,
  onRoleSaved,
  onHandOver,
  onRemove,
}: Props) {
  const { role, chosen, isSaving, setChosen, handleSave } = useManagePerson({
    orgId: org.id,
    member,
    onRoleSaved,
  });
  const { them } = wordsFor(member);
  const isPlain = role === "member" && !member.is_owner;

  return (
    <>
      <div className="flex flex-col gap-3">
        <Text variant="small" weight="medium" tone="secondary">
          Role
        </Text>
        {isOwner ? (
          <RoleChoices
            value={chosen}
            onChange={setChosen}
            disabled={isSaving}
          />
        ) : (
          <>
            <div className="flex flex-col rounded-xl bg-surface-muted p-3">
              <Text variant="body" weight="medium">
                {memberRoleLabel(member)}
              </Text>
              <Text variant="small" tone="secondary">
                {member.is_owner
                  ? OWNER_DESCRIPTION
                  : getRole(role).description}
              </Text>
            </div>
            <Text variant="small" tone="muted">
              {isPlain
                ? `Only ${theOwner(ownerName)} can change roles.`
                : `Only ${theOwner(ownerName)} can change roles or remove someone with a role.`}
            </Text>
          </>
        )}
      </div>
      {chosen !== role ? (
        <div className="flex flex-col gap-2 border-t border-separator pt-4">
          <Button className="w-full" loading={isSaving} onClick={handleSave}>
            Make {them} {getRole(chosen).withArticle}
          </Button>
          <Button
            variant="secondary"
            className="w-full"
            disabled={isSaving}
            onClick={() => setChosen(role)}
          >
            Keep as {getRole(role).name}
          </Button>
        </div>
      ) : isOwner || isPlain ? (
        <>
          {isOwner ? (
            <ActionRow
              icon={CrownIcon}
              title={`Make ${them} the owner`}
              detail="You become an admin. See what changes first."
              action={onHandOver}
            />
          ) : null}
          <div className="border-t border-separator pt-4">
            <Button
              variant="link-quiet"
              size="inline"
              tone="error-strong"
              leadingIcon={UserRemove01Icon}
              onClick={onRemove}
            >
              <Text
                as="span"
                variant="body"
                weight="medium"
                tone="inherit"
                className="text-left whitespace-normal"
              >
                Remove {them} from {org.name}
              </Text>
            </Button>
          </div>
        </>
      ) : null}
    </>
  );
}
