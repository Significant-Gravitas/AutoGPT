"use client";

import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { useChatWork } from "@/app/(platform)/components/PlanLine/useChatWork";
import { Expert } from "@/app/api/__generated__/models/expert";
import { Button } from "@/components/atoms/Button/Button";
import { getCategoryHex } from "@/components/molecules/ExpertAvatar/colors";
import { ExpertIdentityDetails } from "@/components/molecules/ExpertIdentityDetails/ExpertIdentityDetails";
import { CategoryTag } from "@/app/(platform)/marketplace/components/CategoryChip/CategoryTag";
import { BubbleChatIcon } from "@hugeicons/core-free-icons";
import { getExpertCover } from "../../helpers";
import { ExpertCover } from "../../components/ExpertTeamCard/components/ExpertCover";
import { IntegrationIcons } from "../../components/ExpertTeamCard/components/IntegrationIcons";
import { EditSoulButton } from "../../components/SoulDrawer/EditSoulButton";
import { ExpertAvatarButton } from "./ExpertAvatarButton/ExpertAvatarButton";
import { ExpertBudgetSection } from "./ExpertBudgetSection";

interface Props {
  expert: Expert;
  isSoulWaiting: boolean;
  onEditSoul: () => void;
  onChat: () => void;
}

export function ExpertDetailHeader({
  expert,
  isSoulWaiting,
  onEditSoul,
  onChat,
}: Props) {
  const { offReason: chatOffReason } = useChatWork();
  const cover = getExpertCover(expert);
  const topic = expert.categories?.[0];

  // From sm up the budget card sits on the cover's top right, in the cover's
  // own grid cell, so the cover grows to hold however many limits it shows
  // and the row with Chat and Edit Soul always starts below it.
  return (
    <header className="relative flex flex-col sm:grid sm:grid-cols-1">
      <div className="relative sm:col-start-1 sm:row-start-1 sm:flex sm:flex-col">
        <ExpertCover
          className="h-36 sm:h-auto sm:min-h-36 sm:flex-1"
          color={cover.color}
          art={cover.art}
        />
        {topic ? (
          <CategoryTag
            category={topic}
            size="medium"
            className="absolute top-4 left-4 h-7 px-2.5 text-body-sm leading-inherit"
          />
        ) : null}
      </div>

      <div className="flex flex-col gap-4 sm:row-start-2 sm:flex-row sm:items-center">
        <span className="relative z-raised -mt-12 ml-4 block shrink-0">
          <ExpertAvatarButton expert={expert} />
        </span>
        <div className="min-w-0 flex-1">
          <ExpertIdentityDetails
            name={expert.name}
            role={expert.role}
            jobTitle={expert.job_title}
            size="page"
            nameAlign="baseline"
            areaColor={getCategoryHex(topic)}
          />
          <div className="mt-2 flex items-center gap-2 empty:hidden">
            <IntegrationIcons
              expertName={expert.name}
              providers={expert.credential_providers ?? []}
            />
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <EditSoulButton isWaiting={isSoulWaiting} onClick={onEditSoul} />
          <WorkButton
            offReason={chatOffReason}
            variant="primary"
            size="small"
            leadingIcon={BubbleChatIcon}
            onClick={onChat}
          >
            Chat
          </WorkButton>
        </div>
      </div>
      <ExpertBudgetSection
        expert={expert}
        color={cover.color}
        className="order-last mt-4 gap-2 rounded-xl bg-surface/75 px-3.5 py-2.5 shadow-sm ring-1 ring-foreground-base/5 backdrop-blur-md sm:relative sm:order-none sm:col-start-1 sm:row-start-1 sm:m-4 sm:w-64 sm:self-start sm:justify-self-end"
      />
    </header>
  );
}
