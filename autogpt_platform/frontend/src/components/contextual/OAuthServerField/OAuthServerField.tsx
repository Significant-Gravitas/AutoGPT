"use client";

import { Input } from "@/components/atoms/Input/Input";

import type { OAuthServerState } from "./useOAuthServer";

interface Props {
  server: OAuthServerState;
}

export function OAuthServerField({ server }: Props) {
  if (!server.rule || !server.isRequired) return null;

  return (
    <Input
      id="oauth-server"
      label={server.rule.label}
      placeholder={server.rule.placeholder}
      hint={server.rule.hint}
      value={server.value}
      error={server.error}
      autoComplete="off"
      spellCheck={false}
      onChange={(event) => server.setValue(event.target.value)}
      onBlur={server.markTouched}
    />
  );
}
