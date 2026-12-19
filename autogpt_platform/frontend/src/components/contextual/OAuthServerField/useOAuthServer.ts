"use client";

import { useState } from "react";

import { getOAuthServerRule } from "./helpers";

/** The account server a sign-in starts on, for a provider that needs one.
 *  An upgrade of an existing connection signs in on that connection's own
 *  server, so it asks for none, unless that connection turns out to be gone:
 *  then the sign-in starts a new connection, on a server the person names. */
export function useOAuthServer(provider: string, credentialID?: string) {
  const rule = getOAuthServerRule(provider);
  const [value, setValue] = useState("");
  const [touched, setTouched] = useState(false);
  const [goneID, setGoneID] = useState<string | null>(null);
  const check = rule ? rule.check(value) : null;
  const host = check && "host" in check ? check.host : null;
  const isRequired =
    Boolean(rule) && (!credentialID || credentialID === goneID);

  function askInsteadOfUpgrading(id: string) {
    setGoneID(id);
    setTouched(true);
  }

  return {
    rule,
    value,
    host,
    isRequired,
    isReady: !isRequired || host !== null,
    error: touched && check && "error" in check ? check.error : undefined,
    goneID,
    setValue,
    markTouched: () => setTouched(true),
    askInsteadOfUpgrading,
  };
}

export type OAuthServerState = ReturnType<typeof useOAuthServer>;
