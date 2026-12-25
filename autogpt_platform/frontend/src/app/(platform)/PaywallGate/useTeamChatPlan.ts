import { usePathname, useSearchParams } from "next/navigation";
import { useShownChatStore } from "@/app/(platform)/copilot/shownChatStore";
import { decodeBuilderTenantScope } from "@/services/org-team/builder";
import { type Org, useOrgTeamStore } from "@/services/org-team/store";
import { HOME_PATH } from "@/services/org-team/useOrganizationNavigation";

/**
 * Whether the chat on screen runs on a team's plan, so it needs no personal
 * one. "pending" while a chat whose link names a team is still opening: the
 * link alone proves nothing, and only the server's answer settles it. "none"
 * everywhere else, for every other chat, and once a chat can't be opened.
 */
export function useTeamChatPlan() {
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const orgs = useOrgTeamStore((state) => state.orgs);
  const chat = useShownChatStore((state) => state.chat);

  const sessionId = searchParams.get("sessionId");
  // Chats open on Home; `/copilot` redirects there.
  if (pathname !== HOME_PATH || !sessionId) return "none";
  const link = decodeBuilderTenantScope(
    searchParams.get("organizationId"),
    searchParams.get("teamId"),
  );
  if (!isTeam(orgs, link?.organizationId)) return "none";
  if (chat?.sessionId !== sessionId) return "pending";
  if (chat.isUnavailable) return "none";
  if (chat.organizationId === undefined) return "pending";
  return isTeam(orgs, chat.organizationId) ? "team" : "none";
}

function isTeam(orgs: Org[], organizationId: string | null | undefined) {
  return orgs.some((org) => org.id === organizationId && !org.isPersonal);
}
