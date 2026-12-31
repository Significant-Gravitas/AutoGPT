"use client";

import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { Button } from "@/components/atoms/Button/Button";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Text } from "@/components/atoms/Text/Text";
import { resolveOrgAvatarUrl } from "@/services/org-team/avatar";

import { LOGO_TYPES } from "./helpers";
import { useLogoField } from "./useLogoField";

interface Props {
  org: OrgResponse;
  onSaved: () => void;
}

export function LogoField({ org, onSaved }: Props) {
  const { fileRef, problem, isUploading, chooseFile, handleFileChange } =
    useLogoField({ org, onSaved });

  return (
    <div className="flex items-center gap-4">
      <OrgTile
        name={org.name}
        avatarUrl={resolveOrgAvatarUrl(org.avatar_url ?? null)}
        size="xlarge"
      />
      <div className="flex flex-col items-start gap-1">
        <Button
          type="button"
          variant="secondary"
          size="small"
          loading={isUploading}
          onClick={chooseFile}
        >
          {org.avatar_url ? "Replace" : "Upload a logo"}
        </Button>
        {problem ? (
          <Text variant="small" tone="error-strong" role="alert">
            {problem}
          </Text>
        ) : (
          <Text variant="small" tone="muted">
            PNG, JPG, GIF or WebP, up to 5 MB.
          </Text>
        )}
      </div>
      <input
        ref={fileRef}
        type="file"
        accept={LOGO_TYPES}
        className="hidden"
        aria-label="Logo"
        onChange={handleFileChange}
      />
    </div>
  );
}
