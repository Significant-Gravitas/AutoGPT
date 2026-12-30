import { Text } from "@/components/atoms/Text/Text";

interface Props {
  message?: string;
}

export function FormError({ message }: Props) {
  if (!message) return null;
  return (
    <Text role="alert" variant="body" tone="danger">
      {message}
    </Text>
  );
}
