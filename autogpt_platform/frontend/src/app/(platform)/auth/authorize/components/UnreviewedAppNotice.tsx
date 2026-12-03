import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/molecules/Alert/Alert";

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

// The backend accepts https anywhere, http only on this computer, and an
// app's own link scheme, so the scheme says where the user ends up.
function destinationOf(redirectURI: string) {
  try {
    const url = new URL(redirectURI);
    if (url.protocol === "https:") return { kind: "website", label: url.host };
    if (url.protocol === "http:") return { kind: "computer", label: url.host };
    const scheme = redirectURI.startsWith(`${url.protocol}//`)
      ? `${url.protocol}//`
      : url.protocol;
    return { kind: "app", label: scheme };
  } catch {
    return { kind: "website", label: redirectURI };
  }
}
