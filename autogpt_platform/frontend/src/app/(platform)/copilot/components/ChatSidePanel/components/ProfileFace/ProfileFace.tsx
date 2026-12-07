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
import { IntegrationsTab } from "../../../ContextPanel/components/IntegrationsTab/IntegrationsTab";
import { ProfileView } from "./ProfileView";
import { useProfileFace } from "./useProfileFace";

interface Props {
  /** Null in a chat with Otto. */
  expert: ContextPanelExpert | null;
}

const AVATAR_SIZE = 80;

/** Who the chat is with, at a glance: what they are for, their schedules,
 *  the workflows they run and their skills. Each list is a short digest that
 *  leads to the full one. */
export function ProfileFace({ expert }: Props) {
  if (expert) return <ExpertProfile chatExpert={expert} />;
  return <OttoProfile />;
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

function ExpertProfile({ chatExpert }: { chatExpert: ContextPanelExpert }) {
  const { expert, schedules, isLoading, isError } = useProfileFace(
    chatExpert.id,
  );

  if (isLoading) return <ProfileSkeleton />;
  if (isError || !expert) {
    return (
      <Text variant="body" tone="muted" className="px-4 pt-8 text-center">
        Couldn&apos;t load {chatExpert.name}&apos;s profile.
      </Text>
    );
  }

  return (
    <ProfileView
      name={expert.name}
      title={expert.job_title || getExpertRoleLabel(expert.role)}
      avatar={
        <ExpertAvatar
          name={expert.name}
          avatarUrl={expert.avatar_url}
          size={AVATAR_SIZE}
        />
      }
      // The expert's colour, as on its chat bubbles.
      accentHex={getExpertTopicHex({
        avatarUrl: expert.avatar_url,
        categories: expert.categories,
        role: expert.role,
      })}
      about={expert.tagline || expert.bio}
      profileHref={`/team/${expert.id}`}
      schedules={schedules}
      workflows={expert.workflows}
      skills={expert.skills}
      soul={{
        identity: expert.identity,
        voice: expert.voice_preferences,
        boundaries: expert.boundaries,
      }}
      expertId={expert.id}
    >
      {/* The expert's connected services, once it has any, with the same
          add and remove actions as the Tools tab. */}
      <IntegrationsTab hideWhenEmpty />
    </ProfileView>
  );
}

/** Otto's profile: the team's schedules, which he oversees, and the
 *  workflows and skills no hired expert has claimed, as on his own page. */
function OttoProfile() {
  const { schedules, workflows, skills, isLoading } = useAutopilotPage();

  if (isLoading) return <ProfileSkeleton />;

  return (
    <ProfileView
      name="Otto"
      title={AUTOPILOT_ROLE}
      avatar={<AutopilotAvatar size={AVATAR_SIZE} />}
      accentHex={AUTOPILOT_HEX}
      about={AUTOPILOT_BLURB}
      profileHref="/team/autopilot"
      schedules={schedules}
      workflows={workflows}
      skills={skills.map((skill) => skill.name)}
    />
  );
}
