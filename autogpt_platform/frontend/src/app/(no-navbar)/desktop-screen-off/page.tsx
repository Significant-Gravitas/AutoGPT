import { Text } from "@/components/atoms/Text/Text";

export default function DesktopScreenOffPage() {
  return (
    <main className="flex min-h-screen flex-col items-center justify-center gap-2 bg-surface-inverse px-6 text-center">
      <Text variant="large" weight="medium" tone="inverse">
        The screen is off
      </Text>
      <Text variant="body" tone="inverse">
        It turned off when the last turn ended. Open the desktop again from the
        Computer panel to turn it back on.
      </Text>
    </main>
  );
}
