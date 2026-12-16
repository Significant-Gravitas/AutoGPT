import { Badge } from "@/components/atoms/Badge/Badge";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  host: string;
  verified: boolean;
}

export function ClientIdentity({ host, verified }: Props) {
  return (
    <div className="flex items-center justify-center gap-2">
      <Text variant="body" tone="secondary">
        {host}
      </Text>
      <Badge variant={verified ? "success" : "warning"}>
        {verified ? "Verified" : "Not verified"}
      </Badge>
    </div>
  );
}
