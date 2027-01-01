import { Text } from "@/components/atoms/Text/Text";

interface Props {
  appName: string;
  host: string;
  // The page's own button for turning the request down.
  refuseLabel: "Deny" | "Cancel";
}

// A verified app sends people back to its own site, but anyone can start a
// request as it and send the link to someone else.
export function StartedHereNotice({ appName, host, refuseLabel }: Props) {
  return (
    <Text variant="small" tone="secondary" align="center">
      Only continue if you just started this from {appName} ({host}). If someone
      sent you this link, choose {refuseLabel}.
    </Text>
  );
}
