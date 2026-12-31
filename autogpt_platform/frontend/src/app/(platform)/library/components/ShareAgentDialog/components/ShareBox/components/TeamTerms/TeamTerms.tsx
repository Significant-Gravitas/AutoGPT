"use client";

import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { type ReactNode, useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenu,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { capabilityLabel } from "../../../../helpers";
import type { Kept } from "../../../../keptVersion";
import { TermsDrawer } from "./TermsDrawer";
import { TermsMenu } from "./TermsMenu";

/** How a sentence calls a team: its name, or for one the person can't see,
 *  "This team" and "this team". */
export interface TeamNames {
  atStart: string;
  inside: string;
}

export interface TermsProps {
  names: TeamNames;
  capability: string;
  kept: Kept;
  onChangeLevel: (capability: string) => void;
  onChangeKept: (getsEveryChange: boolean) => void;
  onSendChanges: () => void;
  onStop: () => void;
}

interface Props extends TermsProps {
  head: ReactNode;
  isBusy: boolean;
  isDisabled: boolean;
}

/** A team's level, which opens everything about its access: a menu on a
 *  computer, a drawer on a phone. Each choice acts at once. */
export function TeamTerms({ head, isBusy, isDisabled, ...terms }: Props) {
  const isLarge = isLargeScreen(useBreakpoint());
  const [isDrawerOpen, setIsDrawerOpen] = useState(false);
  const level = capabilityLabel(terms.capability);
  const button = (
    <Button
      variant="ghost"
      size="row"
      loading={isBusy}
      disabled={isDisabled}
      aria-label={`${level}. What ${terms.names.inside} gets`}
      withTooltip={false}
      rightIcon={<Icon icon={ArrowDown01Icon} size={16} />}
      onClick={isLarge ? undefined : () => setIsDrawerOpen(true)}
    >
      {level}
    </Button>
  );

  if (isLarge) {
    return (
      <DropdownMenu>
        <DropdownMenuTrigger asChild>{button}</DropdownMenuTrigger>
        <TermsMenu {...terms} />
      </DropdownMenu>
    );
  }
  return (
    <>
      {button}
      <TermsDrawer
        {...terms}
        head={head}
        isOpen={isDrawerOpen}
        setIsOpen={setIsDrawerOpen}
      />
    </>
  );
}
