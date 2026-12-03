import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/molecules/Alert/Alert";
import { destinationOf } from "../helpers";

interface Props {
  appName: string;
  redirectURI: string;
}

// A verified app that signs in through this computer: any program here can
// listen there and give the verified app's name, so the user must have
// started it from that app themselves.
export function LocalAppNotice({ appName, redirectURI }: Props) {
  return (
    <Alert variant="warning">
      <AlertTitle>This goes back to an app on this computer</AlertTitle>
      <AlertDescription>
        Any program on this computer can give itself the name {appName}. Go
        ahead only if you just started this yourself, from {appName}. Afterwards
        you&apos;ll be sent back to it at{" "}
        <strong>{destinationOf(redirectURI).label}</strong>.
      </AlertDescription>
    </Alert>
  );
}
