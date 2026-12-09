"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { AutopilotAvatar } from "@/components/molecules/AutopilotAvatar/AutopilotAvatar";
import {
  AUTOPILOT_HEX,
  getExpertTopicHex,
} from "@/components/molecules/ExpertAvatar/colors";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { getExpertRoleLabel } from "@/services/experts/expert-role-label";
import { useAutopilotPage } from "../../../../../team/autopilot/useAutopilotPage";
import { AUTOPILOT_BLURB, AUTOPILOT_ROLE } from "../../../../../team/helpers";
import type { ContextPanelExpert } from "../../../../store";
import { ExpertNeedsYouSection } from "../../../../../team/[expertId]/components/ExpertNeedsYouSection/ExpertNeedsYouSection";
import { useExpertIntegrationsSection } from "../../../../../team/[expertId]/components/ExpertIntegrationsSection/useExpertIntegrationsSection";
import { ProfileNavigator } from "./ProfileNavigator";
import { useOttoListErrors } from "./useOttoListErrors";
import { useProfileFace } from "./useProfileFace";

interface Props {
  /** Null in a chat with Otto. */
  expert: ContextPanelExpert | null;
  /** Back to the panel's tabs. */
  onBack: () => void;
}

const AVATAR_SIZE = 80;

/** Who the chat is with, at a glance: what they are for, what is waiting on
 *  you, and their schedules, workflows, skills and runs, each opening in the
 *  panel down to a single run. */
export function ProfileFace({ expert, onBack }: Props) {
  if (expert) return <ExpertProfile chatExpert={expert} onBack={onBack} />;
  return <OttoProfile onBack={onBack} />;
}

function ProfileSkeleton() {
  return (
    <div className="flex flex-col items-center gap-3 px-4 pt-8">
      <Skeleton className="size-16 rounded-full" />
      <Skeleton className="h-4 w-32 rounded" />
      <Skeleton className="h-24 w-full rounded-xl" />
    </div>
  );
}

interface ExpertProfileProps {
  chatExpert: ContextPanelExpert;
  onBack: () => void;
}

function ExpertProfile({ chatExpert, onBack }: ExpertProfileProps) {
  const { expert, schedules, skills, runs, listErrors, isLoading, isError } =
    useProfileFace(chatExpert.id);
  const integrations = useExpertIntegrationsSection(chatExpert.id);

  if (isLoading) return <ProfileSkeleton />;
  if (isError || !expert) {
    return (
      <Text variant="body" tone="muted" className="px-4 pt-8 text-center">
        Couldn&apos;t load {chatExpert.name}&apos;s profile.
      </Text>
    );
  }

  return (
    <ProfileNavigator
      key={expert.id}
      profile={{
        name: expert.name,
        title: expert.job_title || getExpertRoleLabel(expert.role),
        avatar: (
          <ExpertAvatar
            name={expert.name}
            avatarUrl={expert.avatar_url}
            size={AVATAR_SIZE}
          />
        ),
        // The expert's colour, as on its chat bubbles.
        accentHex: getExpertTopicHex({
          avatarUrl: expert.avatar_url,
          categories: expert.categories,
          role: expert.role,
        }),
        about: expert.tagline || expert.bio,
        expertId: expert.id,
        schedules,
        workflows: expert.workflows,
        skills,
        runs,
        integrationCount:
          integrations.isLoading || integrations.isError
            ? null
            : integrations.granted.length,
        listErrors,
      }}
      needsYou={<ExpertNeedsYouSection expert={expert} />}
      onBack={onBack}
    />
  );
}

/** Otto's profile: the team's schedules, which he oversees, and the
 *  workflows and skills no hired expert has claimed, as on his own page. */
function OttoProfile({ onBack }: { onBack: () => void }) {
  const { schedules, workflows, skills, isLoading } = useAutopilotPage();
  const listErrors = useOttoListErrors();

  if (isLoading) return <ProfileSkeleton />;

  return (
    <ProfileNavigator
      key="otto"
      profile={{
        name: "Otto",
        title: AUTOPILOT_ROLE,
        avatar: <AutopilotAvatar size={AVATAR_SIZE} />,
        accentHex: AUTOPILOT_HEX,
        about: AUTOPILOT_BLURB,
        expertId: null,
        schedules,
        workflows,
        skills,
        // Runs are read per expert; Otto's are each workflow's own.
        runs: null,
        listErrors,
      }}
      onBack={onBack}
    />
  );
}
