"use client";

import { Button } from "@/components/atoms/Button/Button";
import { MARKETPLACE_EXPERTS_HREF } from "@/lib/constants";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { Search01Icon } from "@hugeicons/core-free-icons";
import { PlanLinkButton } from "./PlanLinkButton";

interface Props {
  /** The company's plan has ended: nobody can be hired or created. */
  isReadOnly: boolean;
  /** Tells the Marketplace who the hire is for. */
  onHire: () => void;
  /** Shows a round search button, for a page that keeps its search folded. */
  search?: { isOpen: boolean; onToggle: () => void };
}

export function TeamHeaderActions({ isReadOnly, onHire, search }: Props) {
  const { createExpert } = useExpertsLabels();

  return (
    <div className="flex flex-wrap items-center gap-2">
      <PlanLinkButton href="/raise" variant="secondary" isReadOnly={isReadOnly}>
        {createExpert}
      </PlanLinkButton>
      <PlanLinkButton
        href={MARKETPLACE_EXPERTS_HREF}
        variant="primary"
        isReadOnly={isReadOnly}
        onClick={onHire}
      >
        Hire expert
      </PlanLinkButton>
      {search ? (
        <Button
          variant="secondary"
          size="icon-sm"
          leadingIcon={Search01Icon}
          aria-label="Search experts"
          aria-expanded={search.isOpen}
          withTooltip={false}
          className="ml-auto"
          onClick={search.onToggle}
        />
      ) : null}
    </div>
  );
}
