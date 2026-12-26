"use client";

import { Button } from "@/components/atoms/Button/Button";
import { MARKETPLACE_EXPERTS_HREF } from "@/lib/constants";

export function TeamHeaderActions() {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Button as="NextLink" href="/raise" variant="secondary" size="small">
        Create an Expert
      </Button>
      <Button
        as="NextLink"
        href={MARKETPLACE_EXPERTS_HREF}
        variant="primary"
        size="small"
      >
        Hire an Expert
      </Button>
    </div>
  );
}
