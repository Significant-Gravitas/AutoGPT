import { useQuery } from "@tanstack/react-query";
import { router, usePathname } from "expo-router";
import type { DrawerContentComponentProps } from "expo-router/drawer";
import { useRef, useState } from "react";

import {
  DRAWER_SESSION_LIMIT,
  groupChatsByExpert,
  type RoutineMatch,
} from "@/features/drawer/helpers";
import { useDrawerSearch } from "@/features/drawer/useDrawerSearch";
import { chatKeys, listSessionsPage } from "@/lib/api/chat";
import { expertKeys, listExperts, type Expert } from "@/lib/api/experts";
import { useSession } from "@/lib/auth/nativeSession";
import { signOut } from "@/lib/session";
import { openHome } from "@/features/home/openHome";

const CHAT_PATH_PREFIX = "/chat/";

export function useAppDrawer(
  navigation: DrawerContentComponentProps["navigation"],
) {
  const pathname = usePathname();
  const session = useSession();
  const [isSearchOpen, setIsSearchOpen] = useState(false);
  const { data, isLoading, isError, refetch, isRefetching } = useQuery({
    queryKey: chatKeys.sessions,
    queryFn: () => listSessionsPage({ limit: DRAWER_SESSION_LIMIT }),
  });
  const experts = useQuery({ queryKey: expertKeys.list, queryFn: listExperts });
  const groups = groupChatsByExpert(data?.sessions ?? [], experts.data ?? []);
  const search = useDrawerSearch({
    groups,
    experts: experts.data ?? [],
    isExpertsLoading: experts.isLoading,
    isExpertsError: experts.isError && !experts.data,
  });

  // Bumped by every way out of the search or the drawer, so a routine's chat
  // lookup that answers after the person went somewhere else stays put.
  const destination = useRef(0);

  const activeSessionID = pathname.startsWith(CHAT_PATH_PREFIX)
    ? pathname.slice(CHAT_PATH_PREFIX.length)
    : undefined;

  function openSearch() {
    setIsSearchOpen(true);
  }

  function closeDrawer() {
    destination.current += 1;
    navigation.closeDrawer();
  }

  function closeSearch() {
    destination.current += 1;
    search.reset();
    setIsSearchOpen(false);
  }

  function openChat(sessionID: string) {
    // The next time the menu opens it shows its rows, not these results.
    closeSearch();
    router.navigate({
      pathname: "/chat/[sessionId]",
      params: { sessionId: sessionID },
    });
    closeDrawer();
  }

  function openExpert(expert: Expert) {
    closeSearch();
    openHome(expert.id);
    closeDrawer();
  }

  // A routine lives in its expert's chat panel, so it opens their latest chat.
  function openRoutine(match: RoutineMatch) {
    void openRoutineChat(match);
  }

  // The drawer's list puts pinned chats first and stops at one page, so this
  // asks for the expert's newest chat; the list's pick stands in offline.
  async function openRoutineChat({ expert }: RoutineMatch) {
    destination.current += 1;
    const ticket = destination.current;
    const listed = groups.find((group) => group.key === expert.id)?.latest;
    const latest = await listSessionsPage({ expertID: expert.id, limit: 1, pinnedFirst: false })
      .then((page) => page.sessions[0])
      .catch(() => listed);
    if (ticket !== destination.current) return;
    if (latest) {
      openChat(latest.id);
      return;
    }
    openExpert(expert);
  }

  function newChat() {
    openHome(null);
    closeDrawer();
  }

  function openTeam() {
    router.navigate("/team");
    closeDrawer();
  }

  function openMarketplace() {
    router.navigate("/marketplace");
    closeDrawer();
  }

  function openFiles() {
    router.navigate("/files");
    closeDrawer();
  }

  function openAllChats() {
    router.navigate("/chats");
    closeDrawer();
  }

  function openSettings() {
    router.navigate("/settings");
    closeDrawer();
  }

  // No closeDrawer: signing out takes this drawer off the screen at once.
  function handleSignOut() {
    void signOut();
  }

  // Names and avatars come from the experts list, so a pull refreshes both.
  function refreshAll() {
    return Promise.all([refetch(), experts.refetch(), search.refetch()]);
  }

  return {
    query: search.query,
    setQuery: search.setQuery,
    scope: search.scope,
    setScope: search.setScope,
    isSearchOpen,
    openSearch,
    closeSearch,
    isSearching: search.query.trim().length > 0,
    groups,
    sections: search.sections,
    isSearchPending: search.isPending,
    searchFailures: search.failures,
    openFile: search.openFile,
    setOpenFile: search.setOpenFile,
    isLoading,
    isError,
    refetch: refreshAll,
    isRefetching,
    email: session?.user.email,
    userName: session?.user.name,
    userImage: session?.user.image,
    activeSessionID,
    openChat,
    openExpert,
    openRoutine,
    newChat,
    openTeam,
    openMarketplace,
    openFiles,
    openAllChats,
    openSettings,
    handleSignOut,
  };
}
