import {
  getGetExpertQueryKey,
  getListExpertsQueryKey,
} from "@/app/api/__generated__/endpoints/experts/experts";
import {
  useGetExpert,
  useGetExpertActivity,
} from "@/services/experts/scoped-queries";
import { useResumeExpertSchedules } from "@/services/experts/scoped-mutations";
import { useGetV1ListExecutionSchedulesForAUser } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { getExpertSchedules, msUntilLimitReset } from "../helpers";
import {
  useIsSoulWaiting,
  useReadSouls,
} from "../components/SoulDrawer/useKeptSoul";
import type { OpenSkill } from "./components/useExpertLearning";

interface Args {
  expertId: string;
  initialTab: string;
  /** The skill, and its version, that the address names. */
  requestedSkill: string | null;
  requestedVersion: string | null;
}

export function useExpertDetailPage({
  expertId,
  initialTab,
  requestedSkill,
  requestedVersion,
}: Args) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [isPickerOpen, setIsPickerOpen] = useState(false);

  const expertQuery = useGetExpert(expertId, {
    query: {
      select: (res) => okData(res) ?? null,
      // A daily or 5-hour meter starts its new window when the old one ends.
      refetchInterval: (query) => msUntilLimitReset(okData(query.state.data)),
    },
  });
  const schedulesQuery = useGetV1ListExecutionSchedulesForAUser({
    query: { select: (res) => okData(res) ?? [] },
  });
  const activityQuery = useGetExpertActivity(expertId, {
    query: { select: (res) => okData(res) ?? null },
  });

  const expert = expertQuery.data ?? null;
  const schedules = expert
    ? getExpertSchedules(expert, schedulesQuery.data ?? [])
    : [];

  const [isFireOpen, setIsFireOpen] = useState(false);
  const [isSoulOpen, setIsSoulOpen] = useState(false);
  const [soulDrawerKey, setSoulDrawerKey] = useState(0);
  const isSoulWaiting = useIsSoulWaiting(expertId);
  useReadSouls(expert ? [expert] : [], expertQuery.dataUpdatedAt);
  const [isChatOpen, setIsChatOpen] = useState(false);
  const [chatDrawerKey, setChatDrawerKey] = useState(0);
  const [chatSeed, setChatSeed] = useState<string | null>(null);
  const [openSkill, setOpenSkill] = useState<OpenSkill | null>(null);
  const [tab, setTab] = useState(initialTab);
  // A deliberate navigation (chat chip, history link) names a new record;
  // follow it instead of keeping the previously opened one. Its drawer is part of
  // the Skills tab.
  useEffect(() => {
    if (!requestedSkill) return;
    setIsSoulOpen(false);
    setIsChatOpen(false);
    setOpenSkill({ name: requestedSkill, versionId: requestedVersion });
    setTab("skills");
  }, [requestedSkill, requestedVersion]);

  const { mutate: resumeSchedules, isPending: isResuming } =
    useResumeExpertSchedules({
      mutation: {
        onSuccess: () => {
          queryClient.invalidateQueries({ queryKey: getListExpertsQueryKey() });
          queryClient.invalidateQueries({
            queryKey: getGetExpertQueryKey(expertId),
          });
        },
        onError: () => {
          toast({
            title: "Could not resume schedules",
            description: "Please try again.",
            variant: "destructive",
          });
        },
      },
    });

  async function refetch() {
    await Promise.all([
      expertQuery.refetch(),
      schedulesQuery.refetch(),
      activityQuery.refetch(),
    ]);
  }

  function openFire() {
    setIsFireOpen(true);
  }

  function closeFire() {
    setIsFireOpen(false);
  }

  // One drawer at a time: Soul, chat or a skill. An open Soul stays as it is.
  function openSoul() {
    if (isSoulOpen) return;
    setIsChatOpen(false);
    setOpenSkill(null);
    setIsSoulOpen(true);
    setSoulDrawerKey((current) => current + 1);
  }

  function closeSoul() {
    setIsSoulOpen(false);
  }

  function toggleChat() {
    if (isChatOpen) {
      setIsChatOpen(false);
      return;
    }
    setIsSoulOpen(false);
    setOpenSkill(null);
    setIsChatOpen(true);
    setChatSeed(null);
    setChatDrawerKey((current) => current + 1);
  }

  function openChatWithPrompt(prompt: string) {
    setIsSoulOpen(false);
    setOpenSkill(null);
    setIsChatOpen(true);
    setChatSeed(prompt);
    setChatDrawerKey((current) => current + 1);
  }

  function closeChat() {
    setIsChatOpen(false);
  }

  function openSkillDrawer(skill: OpenSkill) {
    setIsSoulOpen(false);
    setIsChatOpen(false);
    setOpenSkill(skill);
  }

  return {
    expert,
    // Pending, not loading: the expert waits for the workspace, and a query
    // that waits reports it isn't loading, which read as "not found".
    isLoading: expertQuery.isPending || schedulesQuery.isLoading,
    // Only while there is nothing to show. A later read that fails, as the open
    // Soul's own, would take the page away in the middle of a word.
    isError:
      schedulesQuery.isLoadingError ||
      (expertQuery.isFetched && expert === null),
    refetch,
    schedules,
    activity: activityQuery.data ?? null,
    isActivityLoading: activityQuery.isPending,
    isActivityError: activityQuery.isError,
    isPickerOpen,
    openPicker: () => setIsPickerOpen(true),
    closePicker: () => setIsPickerOpen(false),
    resumeSchedules: () => resumeSchedules({ expertId }),
    isResuming,
    isFireOpen,
    openFire,
    closeFire,
    isSoulOpen,
    soulDrawerKey,
    /** Typed, not saved, and out of sight. */
    isSoulWaiting: isSoulWaiting && !isSoulOpen,
    openSoul,
    closeSoul,
    isChatOpen,
    chatDrawerKey,
    chatSeed,
    toggleChat,
    openChatWithPrompt,
    closeChat,
    tab,
    setTab,
    openSkill,
    openSkillDrawer,
    closeSkill: () => setOpenSkill(null),
  };
}
