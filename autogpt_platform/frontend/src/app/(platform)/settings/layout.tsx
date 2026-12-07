"use client";

import { ReactNode, useState } from "react";
import { usePathname } from "next/navigation";
import { motion, useReducedMotion } from "framer-motion";
import { ScrollArea } from "@/components/molecules/ScrollArea/ScrollArea";
import { SettingsSidebar } from "./components/SettingsSidebar/SettingsSidebar";
import { SettingsMobileNav } from "./components/SettingsMobileNav/SettingsMobileNav";
import { SettingsPanelRowProvider } from "./components/SettingsPanelSlot/SettingsPanelSlot";
import { duration, ease } from "@/components/styles/motion";

export default function SettingsLayout({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const reduceMotion = useReducedMotion();
  const [row, setRow] = useState<HTMLDivElement | null>(null);

  return (
    <SettingsPanelRowProvider value={row}>
      {/* contain-size: the page's content must not stretch the row (and the
          docked panel in it) past the window; the page scrolls inside. */}
      <div
        ref={setRow}
        className="flex h-full w-full overflow-hidden bg-surface-muted contain-size"
      >
        <SettingsSidebar />
        <div className="flex flex-1 flex-col overflow-hidden">
          <SettingsMobileNav />
          <main className="flex-1 overflow-hidden bg-surface-muted">
            {/* Radix lays the scrolled content out as a table, which never
                gets narrower than its content: as a block it reflows to the
                width a docked panel leaves. */}
            <ScrollArea className="h-full [&_[data-radix-scroll-area-viewport]>div]:!block">
              <motion.div
                key={pathname}
                initial={reduceMotion ? { opacity: 0 } : { opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: duration.slow, ease: ease.out }}
                className="mx-auto max-w-[1100px] px-4 pt-2 pb-8 md:pt-10"
              >
                {children}
              </motion.div>
            </ScrollArea>
          </main>
        </div>
      </div>
    </SettingsPanelRowProvider>
  );
}
