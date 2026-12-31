import { Text } from "@/components/atoms/Text/Text";

export function ClosingLine({ children }: { children: string }) {
  return (
    <Text variant="small" tone="muted" className="mx-1">
      {children}
    </Text>
  );
}
