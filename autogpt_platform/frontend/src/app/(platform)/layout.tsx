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
import { AutoPilotBridgeProvider } from "@/contexts/AutoPilotBridgeContext";
import { PlatformChrome } from "./PlatformChrome/PlatformChrome";
import { ProActivationProvider } from "@/services/pro-activation/ProActivationProvider";
import { TrialStatusSync } from "@/services/trials/TrialStatusSync";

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
    <AutoPilotBridgeProvider>
      <ServerUserSeed user={user} />
      <NetworkStatusMonitor />
      <PushNotificationProvider />
      <TrialStatusSync />
      <ProActivationProvider>
        <PlatformChrome
          persistedSidebarOpen={parseSidebarCookie(sidebarCookie)}
          persistedSidebarWidth={parseSidebarWidthCookie(sidebarWidthCookie)}
        >
          {children}
        </PlatformChrome>
      </ProActivationProvider>
    </AutoPilotBridgeProvider>
  );
}
