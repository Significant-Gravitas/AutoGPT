"use client";

import type { ReactNode } from "react";
import { Button } from "@/components/atoms/Button/Button";
import type { ButtonProps } from "@/components/atoms/Button/helpers";
import { BILLING_PATH, useOpenBilling } from "./useOpenBilling";

interface Props extends Pick<
  ButtonProps,
  "variant" | "size" | "tone" | "className"
> {
  organizationId?: string | null;
  href?: string;
  onClick?: () => void;
  children: ReactNode;
}

/** The way to an organization's Billing (`useOpenBilling`): a link, or a
 *  button when that organization has to open first. Nothing for one the
 *  person isn't in. */
export function BillingLink({
  organizationId,
  href = BILLING_PATH,
  onClick,
  children,
  ...style
}: Props) {
  const { openBilling, needsSwitch, canOpenBilling } =
    useOpenBilling(organizationId);

  function openElsewhere() {
    onClick?.();
    void openBilling(href);
  }

  if (!canOpenBilling) return null;
  if (needsSwitch)
    return (
      <Button {...style} onClick={openElsewhere}>
        {children}
      </Button>
    );
  return (
    <Button {...style} as="NextLink" href={href} onClick={onClick}>
      {children}
    </Button>
  );
}
