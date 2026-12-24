import { Text } from "@/components/atoms/Text/Text";

interface Props {
  host: string;
}

// A verified app sends people back to its own site, but anyone can start a
// sign-in as it and send the link to someone else.
export function StartedHereNotice({ host }: Props) {
  return (
    <Text variant="small" tone="secondary" align="center">
      Only continue if you just started this from {host}. If someone sent you
      this link, choose Deny.
    </Text>
  );
}
