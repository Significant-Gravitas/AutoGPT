// The backend accepts https anywhere, http only on this computer, and an
// app's own link scheme, so the scheme says where the user ends up.
export function destinationOf(redirectURI: string) {
  try {
    const url = new URL(redirectURI);
    if (url.protocol === "https:") return { kind: "website", label: url.host };
    if (url.protocol === "http:") return { kind: "computer", label: url.host };
    const scheme = redirectURI.toLowerCase().startsWith(`${url.protocol}//`)
      ? `${url.protocol}//`
      : url.protocol;
    return { kind: "app", label: scheme };
  } catch {
    return { kind: "website", label: redirectURI };
  }
}

// Any program on the device can listen on a loopback port or take an app's
// link, so a verified name proves nothing about who gets the user back.
export function staysOnThisDevice(redirectURI: string) {
  return destinationOf(redirectURI).kind !== "website";
}
