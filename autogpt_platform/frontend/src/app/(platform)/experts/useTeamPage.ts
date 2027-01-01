import { useListExperts } from "@/services/experts/scoped-queries";
import { useGetV1ListExecutionSchedulesForAUser } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { Expert } from "@/app/api/__generated__/models/expert";
import { okData } from "@/app/api/helpers";
import { useState } from "react";
import { SETUP_POLL_MS } from "@/services/experts/useTeamExperts";
import {
  useIsSoulWaiting,
  useReadSouls,
} from "./components/SoulDrawer/useKeptSoul";
import { useCompanyExperts } from "./useCompanyExperts";
import {
  AUTOPILOT_CHAT_TARGET,
  ChatTarget,
  expertToChatTarget,
} from "./components/ExpertChatDrawer/helpers";
import { getExpertSchedules, getHiredExperts, isSettingUp } from "./helpers";

export function useTeamPage() {
  const [pickerExpertId, setPickerExpertId] = useState<string | null>(null);
  const [soulExpertId, setSoulExpertId] = useState<string | null>(null);
  const [soulDrawerKey, setSoulDrawerKey] = useState(0);
  const [chatTarget, setChatTarget] = useState<ChatTarget | null>(null);
  const [chatDrawerKey, setChatDrawerKey] = useState(0);

  const expertsQuery = useListExperts({
    query: {
      select: (res) => (okData(res) ?? []) as Expert[],
      // A fresh hire's skills land after the hire returns; follow them in.
      refetchInterval: (query) =>
        isSettingUp((okData(query.state.data) ?? []) as Expert[])
          ? SETUP_POLL_MS
          : false,
    },
  });
  const schedulesQuery = useGetV1ListExecutionSchedulesForAUser({
    query: { select: (res) => okData(res) ?? [] },
  });
  const hiredExperts = getHiredExperts(expertsQuery.data ?? []);
  const isChatSoulWaiting = useIsSoulWaiting(chatTarget?.expertId ?? null);
  const schedules = schedulesQuery.data ?? [];
  const companyExperts = useCompanyExperts({
    hiredCount: hiredExperts.length,
    isLoading: expertsQuery.isPending,
  });

  const { teamSection } = companyExperts;
  useReadSouls(hiredExperts, expertsQuery.dataUpdatedAt);
  useReadSouls(teamSection.experts, teamSection.readAt);

  function schedulesForExpert(expert: Expert) {
    return getExpertSchedules(expert, schedules);
  }

  function installWorkflow(expertId: string) {
    setPickerExpertId(expertId);
  }

  function closeWorkflowPicker() {
    setPickerExpertId(null);
  }

  function refetch() {
    return Promise.all([expertsQuery.refetch(), schedulesQuery.refetch()]);
  }

  function closeSoul() {
    setSoulExpertId(null);
  }

  function openSoul(expertId: string) {
    if (soulExpertId === expertId) return;
    setChatTarget(null);
    setSoulExpertId(expertId);
    setSoulDrawerKey((current) => current + 1);
  }

  function openChat(expertId: string | null) {
    const expert = hiredExperts.find((candidate) => candidate.id === expertId);
    setSoulExpertId(null);
    setChatTarget(expert ? expertToChatTarget(expert) : AUTOPILOT_CHAT_TARGET);
    setChatDrawerKey((current) => current + 1);
  }

  function closeChat() {
    setChatTarget(null);
  }

  return {
    ...companyExperts,
    hiredExperts,
    schedules,
    schedulesForExpert,
    // Only the roster decides the page's loading and error states: a slow or
    // failing schedules fetch must not hide experts that loaded fine.
    isLoading: expertsQuery.isPending,
    isError: expertsQuery.isError,
    refetch,
    installWorkflow,
    pickerExpertId,
    closeWorkflowPicker,
    soulExpert:
      hiredExperts.find((expert) => expert.id === soulExpertId) ?? null,
    teamSoulExpert:
      companyExperts.teamSection.experts.find(
        (expert) => expert.id === soulExpertId,
      ) ?? null,
    canEditTeamSoul:
      companyExperts.teamSection.permissions?.can_manage ?? false,
    openSoulID: soulExpertId,
    soulDrawerKey,
    openSoul,
    closeSoul,
    chatTarget,
    isChatSoulWaiting,
    chatDrawerKey,
    openChat,
    closeChat,
  };
}
