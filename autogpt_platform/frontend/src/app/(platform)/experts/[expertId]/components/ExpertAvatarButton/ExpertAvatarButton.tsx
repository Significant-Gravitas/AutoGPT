"use client";

import { getExpertTopicHex } from "@/components/molecules/ExpertAvatar/colors";

import { ExpertAvatarRequestCategory } from "@/app/api/__generated__/models/expertAvatarRequestCategory";
import { getExpertVisualCategory } from "@/components/molecules/ExpertAvatar/helpers";
import type { Expert } from "@/app/api/__generated__/models/expert";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { ExpertAvatarPicker } from "@/components/molecules/ExpertAvatarPicker/ExpertAvatarPicker";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { useExpertAvatarButton } from "./useExpertAvatarButton";

interface Props {
  expert: Expert;
}

export function ExpertAvatarButton({ expert }: Props) {
  const { isOpen, setIsOpen, saveAvatar, isPending } = useExpertAvatarButton(
    expert.id,
  );
  const { offReason } = useOrgWork();
  return (
    <>
      <button
        type="button"
        onClick={() => setIsOpen(true)}
        aria-label={`Change ${expert.name}'s appearance`}
        className="size-24 shrink-0 rounded-full focus-visible:ring-2 focus-visible:ring-focus"
      >
        <ExpertAvatar
          name={expert.name}
          avatarUrl={expert.avatar_url}
          size={96}
          // oxlint-disable-next-line design-system/no-restyle -- ExpertAvatar has no bordered variant (src/components is P9's)
          className="rounded-full border border-border-base ring-4 ring-canvas"
          backgroundColor={getExpertTopicHex({
            avatarUrl: expert.avatar_url,
            categories: expert.categories,
            role: expert.role,
          })}
        />
      </button>
      <Dialog
        title={`Change ${expert.name}'s avatar`}
        controlled={{ isOpen, set: setIsOpen }}
      >
        <Dialog.Content>
          {isOpen && (
            <fieldset disabled={isPending} className="min-w-0">
              <ExpertAvatarPicker
                name={expert.name}
                category={
                  Object.values(ExpertAvatarRequestCategory).find(
                    (category) =>
                      category ===
                      getExpertVisualCategory(
                        expert.avatar_url,
                        expert.categories,
                      ),
                  ) ?? "general"
                }
                avatarUrl={expert.avatar_url}
                offReason={offReason}
                onPick={saveAvatar}
              />
            </fieldset>
          )}
        </Dialog.Content>
      </Dialog>
    </>
  );
}
