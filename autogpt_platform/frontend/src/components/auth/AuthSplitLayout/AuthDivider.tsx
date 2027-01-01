import { Text } from "@/components/atoms/Text/Text";

interface Props {
  label?: string;
}

export function AuthDivider({ label = "or" }: Props) {
  return (
    <div className="my-5 flex w-full items-center gap-3">
      <span className="h-px flex-1 bg-surface-active" />
      <Text variant="small" weight="medium" tone="muted">
        {label}
      </Text>
      <span className="h-px flex-1 bg-surface-active" />
    </div>
  );
}
