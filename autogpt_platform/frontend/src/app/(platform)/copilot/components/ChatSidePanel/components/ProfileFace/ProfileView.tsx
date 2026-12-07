"use client";

import {
  AiMagicIcon,
  Calendar03Icon,
  Delete02Icon,
  UserIcon,
  WorkflowSquare01Icon,
} from "@hugeicons/core-free-icons";
import Link from "next/link";
import { type CSSProperties, type ReactNode, useRef, useState } from "react";
import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { SlideSwap } from "@/components/molecules/SlideSwap/SlideSwap";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";
import { humanizeCronExpression } from "@/lib/cron-expression-utils";
import { StackSection } from "../../../WorkspaceFileCards/components/StackSection";
import { DeleteScheduleDialog } from "./DeleteScheduleDialog";
import { ProfileBadge } from "./ProfileBadge";
import { ProfileSoul, type Soul } from "./ProfileSoul";
import { type ProfileListItem, ProfileListView } from "./ProfileListView";
import {
  PROFILE_SECTION_LIMIT,
  ProfileRow,
  ProfileSection,
} from "./ProfileSection";
import { useScheduleRemoval } from "./useScheduleRemoval";

const SKILL_LIMIT = 12;

type ProfileTab = "schedules" | "workflows" | "profile";

interface Props {
  name: string;
  title: string;
  avatar: ReactNode;
  /** The colour of whoever the profile is about. */
  accentHex: string;
  about?: string | null;
  /** Their full page; its tabs are reached with `?tab=`. */
  profileHref: string;
  schedules: GraphExecutionJobInfo[];
  workflows: ExpertWorkflowRef[];
  skills: string[];
  /** Who they are, how they speak and what they won't do. */
  soul?: Soul | null;
  /** Set for an expert, whose own record lists its schedules. */
  expertId?: string | null;
  /** Sections under the skills, e.g. the expert's integrations. */
  children?: ReactNode;
}

/** A profile in the side panel: the badge, a line about them, then short
 *  tabs for their schedules, their workflows and who they are. "See all" swaps the
 *  digest for that section's full list. */
export function ProfileView({
  name,
  title,
  avatar,
  accentHex,
  about,
  profileHref,
  schedules,
  workflows,
  skills,
  soul = null,
  expertId = null,
  children,
}: Props) {
  const removal = useScheduleRemoval(expertId);
  const [list, setList] = useState<"schedules" | "workflows" | null>(null);
  const [tab, setTab] = useState<ProfileTab>("schedules");
  const rootRef = useRef<HTMLDivElement>(null);

  const scheduleItems: ProfileListItem[] = schedules.map((schedule) => ({
    id: schedule.id,
    title: schedule.name,
    detail: humanizeCronExpression(schedule.cron),
    href: `${profileHref}?tab=schedules`,
    action: (
      <Button
        variant="ghost"
        tone="quiet-danger"
        size="icon-bar"
        shape="soft"
        leadingIcon={Delete02Icon}
        aria-label="Delete schedule"
        onClick={() => removal.request(schedule)}
      />
    ),
  }));
  const workflowItems: ProfileListItem[] = workflows.map((workflow) => ({
    id: workflow.id,
    title: workflow.name || "Untitled workflow",
    detail: workflow.schedule_cron
      ? humanizeCronExpression(workflow.schedule_cron)
      : workflow.description,
    href: `${profileHref}?tab=workflows`,
  }));
  const isSchedules = list === "schedules";

  // Switching views starts the new one at its top, not wherever the last
  // one was scrolled to.
  function showView(next: typeof list) {
    rootRef.current
      ?.closest("[data-panel-scroll]")
      ?.scrollTo({ top: 0, behavior: "smooth" });
    setList(next);
  }

  return (
    <div ref={rootRef}>
      <SlideSwap
        viewKey={list ?? "profile"}
        direction={list ? "forward" : "back"}
      >
        {list ? (
          <ProfileListView
            title={isSchedules ? "Schedules" : "Workflows"}
            icon={isSchedules ? Calendar03Icon : WorkflowSquare01Icon}
            items={isSchedules ? scheduleItems : workflowItems}
            onBack={() => showView(null)}
          />
        ) : (
          <div className="flex flex-col gap-6">
            <div className="flex flex-col items-center gap-3 px-4 text-center">
              <div className="self-stretch">
                <ProfileBadge
                  name={name}
                  title={title}
                  avatar={avatar}
                  accentHex={accentHex}
                />
              </div>
              {about && (
                <Text
                  variant="body"
                  tone="secondary"
                  className="line-clamp-4 max-w-xs"
                >
                  {about}
                </Text>
              )}
            </div>

            <TabsLine
              variant="pill"
              value={tab}
              onValueChange={(value) => setTab(value as ProfileTab)}
            >
              <div className="flex justify-center">
                <TabsLineList>
                  <TabsLineTrigger value="schedules" icon={Calendar03Icon}>
                    Schedules
                  </TabsLineTrigger>
                  <TabsLineTrigger
                    value="workflows"
                    icon={WorkflowSquare01Icon}
                  >
                    Workflows
                  </TabsLineTrigger>
                  <TabsLineTrigger value="profile" icon={UserIcon}>
                    Profile
                  </TabsLineTrigger>
                </TabsLineList>
              </div>
              <TabsLineContent value="schedules" className="mt-4">
                <ProfileSection
                  title="Schedules"
                  total={scheduleItems.length}
                  onSeeAll={() => showView("schedules")}
                  emptyMessage="Nothing scheduled."
                >
                  {scheduleItems.slice(0, PROFILE_SECTION_LIMIT).map((item) => (
                    <ProfileRow key={item.id} icon={Calendar03Icon} {...item} />
                  ))}
                </ProfileSection>
              </TabsLineContent>
              <TabsLineContent value="workflows" className="mt-4">
                <ProfileSection
                  title="Workflows"
                  total={workflowItems.length}
                  onSeeAll={() => showView("workflows")}
                  emptyMessage={`${name} has no workflows yet.`}
                >
                  {workflowItems.slice(0, PROFILE_SECTION_LIMIT).map((item) => (
                    <ProfileRow
                      key={item.id}
                      icon={WorkflowSquare01Icon}
                      {...item}
                    />
                  ))}
                </ProfileSection>
              </TabsLineContent>
              <TabsLineContent
                value="profile"
                className="mt-4 flex flex-col gap-6"
              >
                {soul && <ProfileSoul {...soul} />}
                {skills.length > 0 && (
                  <StackSection title="Skills" count={skills.length} plain>
                    <div
                      style={
                        {
                          "--skill-accent": `color-mix(in srgb, ${accentHex} 70%, rgb(var(--color-foreground-strong)))`,
                        } as CSSProperties
                      }
                      className="flex flex-wrap gap-1.5"
                    >
                      {skills.slice(0, SKILL_LIMIT).map((skill) => (
                        <Link
                          key={skill}
                          href={`${profileHref}?tab=skills`}
                          title={skill}
                          className="flex max-w-full items-center gap-1.5 rounded-lg border border-border-base bg-surface px-2.5 py-1 transition-colors duration-fast ease-out hover:bg-surface-hover focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
                        >
                          <Icon
                            icon={AiMagicIcon}
                            size={14}
                            className="shrink-0 text-(--skill-accent)"
                          />
                          <Text
                            as="span"
                            variant="body"
                            tone="primary"
                            className="truncate"
                          >
                            {skill}
                          </Text>
                        </Link>
                      ))}
                      {skills.length > SKILL_LIMIT && (
                        <Link
                          href={`${profileHref}?tab=skills`}
                          className="flex items-center rounded-lg px-2 py-1 transition-colors duration-fast ease-out hover:bg-surface-hover focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
                        >
                          <Text
                            as="span"
                            variant="small"
                            weight="medium"
                            tone="secondary"
                          >
                            +{skills.length - SKILL_LIMIT} more
                          </Text>
                        </Link>
                      )}
                    </div>
                  </StackSection>
                )}
                {children}
              </TabsLineContent>
            </TabsLine>
          </div>
        )}
      </SlideSwap>
      <DeleteScheduleDialog
        scheduleName={removal.pending?.name ?? null}
        isDeleting={removal.isDeleting}
        onConfirm={removal.confirm}
        onCancel={removal.cancel}
      />
    </div>
  );
}
