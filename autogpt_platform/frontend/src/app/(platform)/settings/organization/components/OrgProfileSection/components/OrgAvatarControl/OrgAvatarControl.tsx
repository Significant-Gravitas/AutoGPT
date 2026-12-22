"use client";

import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import {
  Avatar,
  AvatarFallback,
  AvatarImage,
} from "@/components/atoms/Avatar/Avatar";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import {
  isProtectedOrgAvatarUrl,
  resolveOrgAvatarUrl,
} from "@/services/org-team/avatar";

import { getOrgInitials } from "./helpers";
import { useOrgAvatarControl } from "./useOrgAvatarControl";

interface Props {
  org: OrgResponse;
  isAdmin: boolean;
  onSaved: () => void;
}

export function OrgAvatarControl({ org, isAdmin, onSaved }: Props) {
  const { fileRef, isPending, openFilePicker, handleFileChange } =
    useOrgAvatarControl({ org, onSaved });
  const avatarUrl = resolveOrgAvatarUrl(org.avatar_url);

  return (
    <div className="flex items-center gap-4" data-testid="org-avatar-control">
      <Avatar className="h-16 w-16 bg-surface-hover">
        {avatarUrl ? (
          <AvatarImage
            src={avatarUrl}
            alt={org.name}
            width={64}
            height={64}
            unoptimized={isProtectedOrgAvatarUrl(avatarUrl)}
          />
        ) : null}
        <AvatarFallback accessibleLabel={org.name}>
          <span
            className="flex h-full w-full items-center justify-center text-lead font-medium text-foreground-secondary"
            data-testid="org-avatar-initials"
          >
            {getOrgInitials(org.name)}
          </span>
        </AvatarFallback>
      </Avatar>

      {isAdmin ? (
        <div className="flex flex-col gap-1">
          <Button
            type="button"
            variant="secondary"
            size="small"
            loading={isPending}
            onClick={openFilePicker}
          >
            Change
          </Button>
          <Text variant="small" className="text-foreground-tertiary">
            PNG, JPG, GIF or WebP.
          </Text>
        </div>
      ) : null}

      <input
        ref={fileRef}
        type="file"
        accept="image/png,image/jpeg,image/webp,image/gif"
        className="hidden"
        aria-label="Upload organization avatar"
        onChange={handleFileChange}
      />
    </div>
  );
}
