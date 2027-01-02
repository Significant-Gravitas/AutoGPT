import type { Expert } from "@/app/api/__generated__/models/expert";
import { CategoryTag } from "@/app/(platform)/marketplace/components/CategoryChip/CategoryTag";
import { getCategoryHex } from "@/components/molecules/ExpertAvatar/colors";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { ExpertTagline } from "@/components/molecules/ExpertIdentityDetails/components/ExpertTagline";
import { ExpertIdentityDetails } from "@/components/molecules/ExpertIdentityDetails/ExpertIdentityDetails";
import type { ReactNode } from "react";
import { getExpertCover } from "../../../helpers";
import { CardStats } from "../../CardStats";
import { type CoverStatus, ExpertCover } from "./ExpertCover";

interface Props {
  expert: Pick<
    Expert,
    | "id"
    | "name"
    | "avatar_url"
    | "color"
    | "role"
    | "job_title"
    | "tagline"
    | "categories"
  >;
  status: CoverStatus;
  /** Beside the face, such as what it has spent. */
  meter?: ReactNode;
  /** After its topic: marks and the logos of what it works with. */
  badges: ReactNode;
  stats: ReactNode;
}

/** What a card says about an expert, whoever it belongs to. */
export function ExpertCardBody({
  expert,
  status,
  meter,
  badges,
  stats,
}: Props) {
  const cover = getExpertCover(expert);
  // The area the expert works in, in the chip the marketplace already uses.
  const topic = expert.categories?.[0];

  return (
    <>
      <ExpertCover color={cover.color} status={status} art={cover.art} />

      <div className="flex w-full items-start gap-3 px-2">
        <span className="relative z-raised -mt-12 ml-1 block shrink-0">
          <ExpertAvatar
            name={expert.name}
            avatarUrl={expert.avatar_url}
            color={expert.color}
            backgroundColor={cover.color}
            size={88}
            // oxlint-disable-next-line design-system/no-restyle -- ExpertAvatar has no bordered variant (src/components is P9's)
            className="rounded-full border border-border-base ring-4 ring-surface"
          />
        </span>
        {meter}
      </div>

      <div className="mt-2 flex w-full flex-col items-start gap-1 px-2 pl-5 text-left">
        <ExpertIdentityDetails
          name={expert.name}
          role={expert.role}
          jobTitle={expert.job_title}
          nameAlign="baseline"
          areaColor={getCategoryHex(topic)}
        />
        <div className="flex items-center gap-2 empty:hidden">
          {topic ? <CategoryTag category={topic} /> : null}
          {badges}
        </div>
        <ExpertTagline tagline={expert.tagline} compact />
      </div>

      <div className="mt-3 flex w-full flex-wrap items-center gap-x-3 gap-y-1 px-2 pl-5">
        <CardStats>{stats}</CardStats>
      </div>
    </>
  );
}
