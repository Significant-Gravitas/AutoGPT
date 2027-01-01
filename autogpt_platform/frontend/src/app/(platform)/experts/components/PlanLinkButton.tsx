import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";

interface Props {
  href: string;
  variant: "primary" | "secondary";
  /** Why it is off (`useOrgWork`): greyed then, and leads nowhere. */
  offReason: string | null;
  onClick?: () => void;
  /** Across the whole box that holds it. */
  isWide?: boolean;
  children: string;
}

/** A link to something that needs the organization's plan. */
export function PlanLinkButton({
  href,
  variant,
  offReason,
  onClick,
  isWide,
  children,
}: Props) {
  const className = isWide ? "w-full" : undefined;
  if (offReason) {
    return (
      <ReadOnlyReasonTooltip reason={offReason}>
        <Button variant={variant} size="small" className={className} disabled>
          {children}
        </Button>
      </ReadOnlyReasonTooltip>
    );
  }
  return (
    <Button
      as="NextLink"
      href={href}
      variant={variant}
      size="small"
      className={className}
      onClick={onClick}
    >
      {children}
    </Button>
  );
}
