"use client";

import { useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";

import { OAuthServerField } from "@/components/contextual/OAuthServerField/OAuthServerField";

import { useConnectLabel, useConnectOwner } from "../../owner/ConnectOwner";
import { ConnectOwnerField } from "../../owner/ConnectOwnerField";
import { FailureLine } from "./FailureLine";
import { useOAuthConnect } from "./useOAuthConnect";
import { LinkSquare01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  provider: string;
  providerName: string;
  buttonLabel?: string;
  /** Whose terms a linked run falls under, where that is not AutoGPT's. The
   *  sign-in window is a product ("ChatGPT") and the terms are a company's
   *  ("OpenAI"), so this is named separately rather than reusing the label
   *  on the button. */
  termsNotice?: string;
  onSuccess: (credential?: CredentialsMetaResponse) => void;
}

export function OAuthConnectButton({
  provider,
  providerName,
  buttonLabel,
  termsNotice,
  onSuccess,
}: Props) {
  const [failure, setFailure] = useState<string | null>(null);
  const { connect, isPending, server } = useOAuthConnect({
    provider,
    onSuccess,
    sayInPage: setFailure,
  });
  const label = useConnectLabel(
    "Sign in",
    buttonLabel ?? `Continue with ${providerName}`,
  );

  const choice = useConnectOwner();

  function handleClick() {
    if (choice?.readAsksAgain) void choice.readAsksAgain(provider);
    else void connect();
  }

  return (
    <div className="flex flex-col gap-3">
      <Text variant="body" tone="body">
        We&apos;ll open a {providerName} sign-in window. Approve access there to
        finish connecting.
      </Text>
      <OAuthServerField server={server} />
      <FailureLine line={failure} />
      <ConnectOwnerField isSignIn provider={provider} />
      <Button
        type="button"
        variant="primary"
        size="large"
        onClick={handleClick}
        loading={isPending}
        // Until what the service is going to ask for is read, and said above.
        disabled={choice?.areAsksLoading}
        rightIcon={<Icon icon={LinkSquare01Icon} size={18} />}
      >
        {label}
      </Button>
      {termsNotice && (
        <Text variant="small" tone="muted">
          Linked runs are sent to {termsNotice} under your own account and
          follow {termsNotice}&apos;s terms.
        </Text>
      )}
    </div>
  );
}
