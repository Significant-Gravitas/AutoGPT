import { Text } from "@/components/atoms/Text/Text";

interface Props {
  reason: string;
  details: string[];
}

export function CardReason({ reason, details }: Props) {
  return (
    <div className="-mt-1 flex flex-col gap-1">
      {[reason, ...details].map((line, index) => (
        <Text
          key={`${index}-${line}`}
          variant="body"
          leading="5"
          tone="muted"
          className="break-words"
        >
          {line}
        </Text>
      ))}
    </div>
  );
}
