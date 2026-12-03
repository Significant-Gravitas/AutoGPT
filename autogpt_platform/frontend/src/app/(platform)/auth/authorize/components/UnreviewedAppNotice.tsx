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
        <strong>{destination.label}</strong>, where you&apos;ll be sent
        afterwards.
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
// app's own link scheme, so the scheme says where the user ends up, as does
// https to the loopback interface.
const LOOPBACK_HOST = /^(localhost|127(\.\d{1,3}){3}|\[::1\])$/;

function destinationOf(redirectURI: string) {
  try {
    const url = new URL(redirectURI);
    const web = url.protocol === "http:" || url.protocol === "https:";
    if (web && (url.protocol === "http:" || LOOPBACK_HOST.test(url.hostname)))
      return { kind: "computer", label: url.host };
    if (web) return { kind: "website", label: url.host };
    const scheme = redirectURI.toLowerCase().startsWith(`${url.protocol}//`)
      ? `${url.protocol}//`
      : url.protocol;
    return { kind: "app", label: scheme };
  } catch {
    return { kind: "website", label: redirectURI };
  }
}
