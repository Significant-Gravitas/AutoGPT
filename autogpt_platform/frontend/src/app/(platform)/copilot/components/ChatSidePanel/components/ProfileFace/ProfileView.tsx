"use client";

import {
  Activity01Icon,
  AiMagicIcon,
  ArrowLeft02Icon,
  ArrowRight01Icon,
  Calendar03Icon,
  PlugSocketIcon,
  WorkflowSquare01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import type { ReactNode } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import type { ProfileData, ProfileListKind } from "./helpers";
import { ProfileBadge } from "./ProfileBadge";

interface Props {
  profile: ProfileData;
  onOpenList: (kind: ProfileListKind) => void;
  /** Opens the expert's integrations; the row shows only with one. */
  onOpenIntegrations?: () => void;
  /** Back to the panel's tabs. */
  onBack?: () => void;
  /** What is waiting on the user, above the lists; renders nothing when
   *  nothing is. */
  needsYou?: ReactNode;
}

/** Who the chat is with, at a glance: the badge, a line about them and what
 *  they have. Each list opens in the panel; the full page is the panel's
 *  own corner button. */
export function ProfileView({
  profile,
  onOpenList,
  onOpenIntegrations,
  onBack,
  needsYou,
}: Props) {
  const { name, title, avatar, accentHex, about, listErrors = {} } = profile;

  return (
    <div className="relative flex flex-col gap-6">
      {onBack && (
        <Button
          variant="ghost"
          size="icon-bar"
          shape="soft"
          leadingIcon={ArrowLeft02Icon}
          onClick={onBack}
          aria-label="Back"
          className="absolute top-2 left-0 z-raised"
        />
      )}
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

      {needsYou}

      <div className="rounded-xl border border-border-base bg-surface p-1.5">
        <ProfileNavRow
          icon={Calendar03Icon}
          label="Schedules"
          count={profile.schedules.length}
          isError={!!listErrors.schedules}
          onClick={() => onOpenList("schedules")}
        />
        <ProfileNavRow
          icon={WorkflowSquare01Icon}
          label="Workflows"
          count={profile.workflows.length}
          isError={!!listErrors.workflows}
          onClick={() => onOpenList("workflows")}
        />
        <ProfileNavRow
          icon={AiMagicIcon}
          label="Skills"
          count={profile.skills.length}
          isError={!!listErrors.skills}
          onClick={() => onOpenList("skills")}
        />
        {profile.runs && (
          <ProfileNavRow
            icon={Activity01Icon}
            label="Runs"
            count={profile.runs.length}
            isError={!!listErrors.runs}
            onClick={() => onOpenList("runs")}
          />
        )}
        {onOpenIntegrations && (
          <ProfileNavRow
            icon={PlugSocketIcon}
            label="Integrations"
            count={profile.integrationCount ?? null}
            isError={false}
            onClick={onOpenIntegrations}
          />
        )}
      </div>
    </div>
  );
}

interface NavRowProps {
  icon: IconSvgElement;
  label: string;
  /** Null while it is not known, which shows no number. */
  count: number | null;
  /** The list failed to load, so its count would be a guess. */
  isError: boolean;
  onClick: () => void;
}

function ProfileNavRow({ icon, label, count, isError, onClick }: NavRowProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="flex w-full items-center gap-3 rounded-lg px-2.5 py-2 text-left transition-colors duration-fast ease-out hover:bg-surface-hover/70 focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
    >
      <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-surface-hover">
        <Icon icon={icon} size={16} tone="secondary" />
      </span>
      <Text as="span" variant="body" tone="primary" className="flex-1">
        {label}
      </Text>
      <Text as="span" variant="body" tone="muted" tabular>
        {isError ? "Couldn't load" : count}
      </Text>
      <Icon icon={ArrowRight01Icon} size={16} tone="muted" />
    </button>
  );
}
