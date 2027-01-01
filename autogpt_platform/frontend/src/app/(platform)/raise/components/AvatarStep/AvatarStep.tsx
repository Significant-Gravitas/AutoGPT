"use client";

import type { ExpertAvatarRequestCategory } from "@/app/api/__generated__/models/expertAvatarRequestCategory";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { ExpertAvatarPicker } from "@/components/molecules/ExpertAvatarPicker/ExpertAvatarPicker";
import { cn } from "@/lib/utils";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { bubbleClassFor } from "../ColorStep/helpers";

interface Props {
  name: string;
  category: ExpertAvatarRequestCategory;
  color: string | null;
  avatarUrl: string | null;
  onPick: (avatarUrl: string) => void;
}

export function AvatarStep({
  name,
  category,
  color,
  avatarUrl,
  onPick,
}: Props) {
  const { offReason } = useOrgWork();
  if (avatarUrl) {
    return (
      <div
        className={cn(
          "ml-auto flex w-fit items-center gap-3 rounded-pill border py-2 pr-5 pl-2",
          bubbleClassFor(color) ?? "border-brand bg-brand/5",
        )}
      >
        <ExpertAvatar
          name={name || "Your expert"}
          avatarUrl={avatarUrl}
          size={40}
        />
        <span className="text-body font-medium text-foreground-base">
          {name ? `${name} has an avatar` : "Picture set"}
        </span>
      </div>
    );
  }

  return (
    <ExpertAvatarPicker
      name={name}
      category={category}
      offReason={offReason}
      onPick={onPick}
    />
  );
}
