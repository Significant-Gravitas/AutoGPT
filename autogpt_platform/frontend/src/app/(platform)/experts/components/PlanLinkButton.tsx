import { Button } from "@/components/atoms/Button/Button";

interface Props {
  href: string;
  variant: "primary" | "secondary";
  /** The company's plan has ended: greyed, and leads nowhere. */
  isReadOnly: boolean;
  children: string;
}

/** A link to something that needs the company's plan. */
export function PlanLinkButton({ href, variant, isReadOnly, children }: Props) {
  if (isReadOnly) {
    return (
      <Button variant={variant} size="small" disabled>
        {children}
      </Button>
    );
  }
  return (
    <Button as="NextLink" href={href} variant={variant} size="small">
      {children}
    </Button>
  );
}
