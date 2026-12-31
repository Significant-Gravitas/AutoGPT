import { ServerUserSeed } from "@/components/auth/ServerUserSeed";
import {
  parseSidebarCookie,
  parseSidebarWidthCookie,
  SIDEBAR_COOKIE_NAME,
  SIDEBAR_WIDTH_COOKIE_NAME,
} from "@/components/molecules/Sidebar/sidebar-cookie";
import { NetworkStatusMonitor } from "@/services/network-status/NetworkStatusMonitor";
import { getFirstRenderUser } from "@/lib/auth/server/getFirstRenderUser";
import { cookies } from "next/headers";
import { PushNotificationProvider } from "@/services/push-notifications/PushNotificationProvider";
import { ReactNode } from "react";
import { PlatformChrome } from "./PlatformChrome/PlatformChrome";
import { PlanReturnNotice } from "@/services/org-team/PlanReturnNotice";
import { ProActivationProvider } from "@/services/pro-activation/ProActivationProvider";
import { TrialStatusSync } from "@/services/trials/TrialStatusSync";
import { WebPresenceReporter } from "@/services/web-presence/WebPresenceReporter";

export default async function PlatformLayout({
  children,
}: {
  children: ReactNode;
}) {
  const cookieStore = await cookies();
  const sidebarCookie = cookieStore.get(SIDEBAR_COOKIE_NAME)?.value;
  const sidebarWidthCookie = cookieStore.get(SIDEBAR_WIDTH_COOKIE_NAME)?.value;
  const user = await getFirstRenderUser();
  return (
    <>
      <ServerUserSeed user={user} />
      <NetworkStatusMonitor />
      <PushNotificationProvider />
      <WebPresenceReporter />
      <TrialStatusSync />
      <PlanReturnNotice />
      <ProActivationProvider>
        <PlatformChrome
          persistedSidebarOpen={parseSidebarCookie(sidebarCookie)}
          persistedSidebarWidth={parseSidebarWidthCookie(sidebarWidthCookie)}
        >
          {children}
        </PlatformChrome>
      </ProActivationProvider>
    </>
  );
}
