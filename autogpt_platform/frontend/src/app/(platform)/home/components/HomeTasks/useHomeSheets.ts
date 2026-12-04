import { useState } from "react";
import { expertKey } from "./helpers";
import type {
  HomeTaskCardView,
  HomeTaskExpertView,
  HomeTasksCallbacks,
  HomeTasksView,
} from "./types";

/** The Expert sheet, the finished-work sheet and the scheduled sheet. */
export function useHomeSheets(
  view: HomeTasksView,
  open: HomeTaskCardView[],
  callbacks: HomeTasksCallbacks,
) {
  const [memberKey, setMemberKey] = useState<string | null>(null);
  const [isFinishedOpen, setIsFinishedOpen] = useState(false);
  const [isScheduledOpen, setIsScheduledOpen] = useState(false);

  const member =
    view.team.find((item) => expertKey(item.expert) === memberKey) ?? null;
  const ofMember = <T extends { expert: HomeTaskExpertView }>(items: T[]) =>
    items.filter((item) => expertKey(item.expert) === memberKey);

  function openMember(expert: HomeTaskExpertView) {
    setMemberKey(expertKey(expert));
    callbacks.onOpenExpert?.(expert.id);
  }

  function openFinished() {
    setIsFinishedOpen(true);
    callbacks.onOpenFinished?.();
  }

  return {
    member,
    memberCards: ofMember(open),
    memberScheduled: ofMember(view.scheduled),
    openMember,
    closeMember: () => setMemberKey(null),
    messageMember: () =>
      member && callbacks.onMessageExpert?.(member.expert.id),
    isFinishedOpen,
    setIsFinishedOpen,
    openFinished,
    isScheduledOpen,
    setIsScheduledOpen,
    openScheduled: () => setIsScheduledOpen(true),
  };
}
