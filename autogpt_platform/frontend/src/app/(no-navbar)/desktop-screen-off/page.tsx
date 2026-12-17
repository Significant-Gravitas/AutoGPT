import type { Metadata } from "next";
import { Text } from "@/components/atoms/Text/Text";

export const metadata: Metadata = {
  title: "Desktop view ended – AutoGPT Platform",
};

export default function DesktopScreenOffPage() {
  return (
    <main className="flex min-h-screen flex-col items-center justify-center gap-2 bg-surface-inverse px-6 text-center">
      <Text variant="large" weight="medium" tone="inverse">
        This view of the screen has ended
      </Text>
      <Text variant="body" tone="inverse">
        Open the desktop from the Computer panel to see the screen again.
      </Text>
    </main>
  );
}
