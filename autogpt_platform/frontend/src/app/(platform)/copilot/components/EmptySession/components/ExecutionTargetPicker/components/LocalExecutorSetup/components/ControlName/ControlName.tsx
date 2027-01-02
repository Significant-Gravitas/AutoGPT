import { Text } from "@/components/atoms/Text/Text";

interface Props {
  children: string;
}

export function ControlName({ children }: Props) {
  return (
    <Text as="span" variant="small" weight="medium" tone="emphasis">
      {children}
    </Text>
  );
}
