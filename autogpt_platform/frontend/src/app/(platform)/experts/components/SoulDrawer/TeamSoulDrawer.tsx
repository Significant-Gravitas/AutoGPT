"use client";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { ExpertSoulSection } from "../../[expertId]/components/ExpertSoulSection";
import { ExpertSidePanel } from "../ExpertSidePanel/ExpertSidePanel";
import { SoulForm } from "./SoulForm";
import type { KeptSoul } from "./useKeptSoul";
import { useTeamSoul } from "./useTeamSoul";

interface Props {
  expert: TeamExpert | null;
  /** Everybody may read it; only who manages the team's experts edits it. */
  canEdit: boolean;
  keptSoul?: KeptSoul;
  onClose: () => void;
}

/** The Soul of a team's expert. It has no memory, so nothing here says what it
 *  has learned. */
export function TeamSoulDrawer({ expert, canEdit, keptSoul, onClose }: Props) {
  return (
    <ExpertSidePanel
      identity={
        expert
          ? {
              name: expert.name,
              avatarUrl: expert.avatar_url,
              color: expert.color,
            }
          : null
      }
      title={expert ? `${expert.name}'s Soul` : ""}
      panelId="soul"
      closeLabel="Close Soul panel"
      onClose={onClose}
    >
      {expert && canEdit ? (
        <EditSoul expert={expert} keptSoul={keptSoul} onClose={onClose} />
      ) : null}
      {expert && !canEdit ? (
        <div className="min-h-0 flex-1 overflow-y-auto px-5 py-5">
          <ExpertSoulSection
            identity={expert.identity}
            voicePreferences={expert.voice_preferences}
            boundaries={expert.boundaries}
          />
        </div>
      ) : null}
    </ExpertSidePanel>
  );
}

interface EditProps {
  expert: TeamExpert;
  keptSoul?: KeptSoul;
  onClose: () => void;
}

function EditSoul({ expert, keptSoul, onClose }: EditProps) {
  const form = useTeamSoul({ expert, keptSoul, onClose });
  return <SoulForm {...form} />;
}
