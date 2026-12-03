import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/molecules/Alert/Alert";
import { destinationOf } from "../helpers";

interface Props {
  redirectURI: string;
}

export function UnreviewedAppNotice({ redirectURI }: Props) {
  return (
    <Alert variant="warning">
      <AlertTitle>AutoGPT hasn&apos;t reviewed this app</AlertTitle>
      <AlertDescription>
        It added itself to ask for access, so its name could be anything.{" "}
        <WhereItSendsYou redirectURI={redirectURI} />
      </AlertDescription>
    </Alert>
  );
}

function WhereItSendsYou({ redirectURI }: Props) {
  const destination = destinationOf(redirectURI);
  if (destination.kind === "website") {
    return (
      <>
        Go ahead only if you just started this yourself and you trust{" "}
        <strong>{destination.label}</strong>: afterwards you&apos;ll be sent
        there, and the site gets this access.
      </>
    );
  }
  if (destination.kind === "app") {
    return (
      <>
        Go ahead only if you just started this yourself, from an app on this
        device. Afterwards you&apos;ll be sent to the app that opens{" "}
        <strong>{destination.label}</strong> links.
      </>
    );
  }
  return (
    <>
      Go ahead only if you just started this yourself, from an app on this
      computer. Afterwards you&apos;ll be sent back to it at{" "}
      <strong>{destination.label}</strong>.
    </>
  );
}
