"use client";

import { UserRemove01Icon } from "@hugeicons/core-free-icons";
import { useId, useState } from "react";

import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useReturnFocus } from "@/components/molecules/Dialog/useReturnFocus";
import {
  Sheet,
  SheetContent,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { useNowMinute } from "@/hooks/useNowMinute";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { RadioMark } from "../../../../../components/JoinPolicyChoice/JoinPolicyChoice";
import { PersonInitials } from "../../../../../components/PersonInitials/PersonInitials";
import { formatDay, teamInSentence } from "../../../../../helpers";
import { firstName, personName } from "../../../../../people";
import { usePersonPanel } from "./usePersonPanel";

interface Props {
  orgID: string;
  team: TeamResponse;
  member: TeamMemberResponse;
  // The team needs one team admin, so its only one can't be changed.
  isOnlyAdmin: boolean;
  onClose: () => void;
  onRemove: () => void;
}

/** One member, for people who can change them: a sheet from the side, or a
 *  drawer on a phone. */
export function PersonPanel(props: Props) {
  const breakpoint = useBreakpoint();
  // Kept while it is open: the other kind would lose what is picked in it.
  const [isLarge] = useState(isLargeScreen(breakpoint));
  const { handleCloseAutoFocus } = useReturnFocus(true, false);
  const panel = usePersonPanel(props);
  const title = personName(props.member);

  function handleOpenChange(open: boolean) {
    if (!open && !panel.isSaving) props.onClose();
  }

  if (isLarge) {
    return (
      <Sheet open onOpenChange={handleOpenChange}>
        <SheetContent
          aria-describedby={undefined}
          onCloseAutoFocus={handleCloseAutoFocus}
          className="w-[26rem] max-w-none overflow-y-auto sm:max-w-none"
        >
          <SheetTitle className="mb-5">{title}</SheetTitle>
          <PersonBody {...props} panel={panel} />
        </SheetContent>
      </Sheet>
    );
  }
  return (
    <Dialog
      title={title}
      forceOpen={panel.isSaving}
      controlled={{ isOpen: true, set: handleOpenChange }}
    >
      <Dialog.Content>
        <PersonBody {...props} panel={panel} />
      </Dialog.Content>
    </Dialog>
  );
}

interface BodyProps extends Props {
  panel: ReturnType<typeof usePersonPanel>;
}

function PersonBody({ team, member, isOnlyAdmin, onRemove, panel }: BodyProps) {
  const id = useId();
  const now = useNowMinute();
  const { isAdmin, setIsAdmin, isChanged, isSaving, save } = panel;
  const first = firstName(member);
  const teamName = teamInSentence(team.name);
  const roles = [
    {
      id: "member",
      isAdmin: false,
      title: "Member",
      detail: "Chats here and uses the team's workflows.",
    },
    {
      id: "admin",
      isAdmin: true,
      title: "Team admin",
      detail:
        "Also adds and removes people, and changes the team's name and who can join.",
    },
  ];

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center gap-3">
        <PersonInitials person={member} size="large" />
        <div className="flex min-w-0 flex-col">
          <Text variant="body" weight="medium" className="truncate">
            {member.email}
          </Text>
          <Text variant="small" tone="muted">
            In {teamName} since {formatDay(member.joined_at, now)}
          </Text>
        </div>
      </div>
      {isOnlyAdmin ? (
        <Text variant="body" tone="secondary">
          {team.name} needs one team admin. Make someone else one first, then
          you can change {first}.
        </Text>
      ) : (
        <>
          <div
            role="radiogroup"
            aria-label={personName(member)}
            className="flex flex-col divide-y divide-separator border-y border-separator"
          >
            {roles.map((role) => (
              <label
                key={role.id}
                className="flex cursor-pointer items-start gap-3 py-3 has-focus-visible:ring-1 has-focus-visible:ring-focus"
              >
                <input
                  type="radio"
                  name={id}
                  checked={role.isAdmin === isAdmin}
                  onChange={() => setIsAdmin(role.isAdmin)}
                  aria-label={role.title}
                  aria-describedby={`${id}-${role.id}`}
                  disabled={isSaving}
                  className="sr-only"
                />
                <RadioMark isOn={role.isAdmin === isAdmin} />
                <span className="flex min-w-0 flex-col">
                  <Text as="span" variant="body" weight="medium">
                    {role.title}
                  </Text>
                  <Text
                    as="span"
                    variant="small"
                    tone="secondary"
                    id={`${id}-${role.id}`}
                  >
                    {role.detail}
                  </Text>
                </span>
              </label>
            ))}
          </div>
          {isChanged ? (
            <Button size="small" loading={isSaving} onClick={() => void save()}>
              Make {first} a {isAdmin ? "team admin" : "member"}
            </Button>
          ) : null}
          <div className="flex flex-col items-start gap-1">
            <Button
              variant="link-quiet"
              size="inline"
              tone="error-strong"
              leadingIcon={UserRemove01Icon}
              disabled={isSaving}
              onClick={onRemove}
            >
              Remove {first} from {teamName}
            </Button>
            <Text variant="small" tone="muted">
              You&apos;ll see what is deleted first.
            </Text>
          </div>
        </>
      )}
    </div>
  );
}
