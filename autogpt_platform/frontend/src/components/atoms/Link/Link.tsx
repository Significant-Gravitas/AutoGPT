import { cn } from "@/lib/utils";
import NextLink from "next/link";
import { forwardRef } from "react";
import { type Tone, tones } from "@/components/styles/tones";

interface LinkProps {
  href: string;
  children: React.ReactNode;
  className?: string;
  isExternal?: boolean;
  onClick?: React.MouseEventHandler<HTMLAnchorElement>;
  variant?: "primary" | "secondary";
  /** `small`: for a link inside small text. */
  size?: "small";
  /** Text colour over the default, from the shared tones. */
  tone?: Tone;
}

export const linkBaseClasses =
  "font-sans text-body font-medium text-foreground-base";

export const linkVariantClasses: Record<
  Required<LinkProps>["variant"],
  string
> = {
  primary: "hover:underline",
  secondary: "underline",
};

export const linkFocusClasses =
  "focus:outline-none focus:ring-2 focus:ring-info focus:ring-offset-2 rounded-sm";

const Link = forwardRef<HTMLAnchorElement, LinkProps>(function Link(
  {
    href,
    children,
    className,
    isExternal = false,
    variant = "primary",
    size,
    tone,
    ...props
  },
  ref,
) {
  const linkClasses = cn(
    linkBaseClasses,
    linkVariantClasses[variant],
    linkFocusClasses,
    size === "small" && "text-caption",
    tone && tones[tone],
    className,
  );

  if (isExternal) {
    return (
      <a
        ref={ref}
        data-slot="link"
        href={href}
        target="_blank"
        rel="noopener noreferrer"
        className={linkClasses}
        {...props}
      >
        {children}
      </a>
    );
  }

  return (
    <NextLink
      ref={ref}
      data-slot="link"
      href={href}
      className={linkClasses}
      {...props}
    >
      {children}
    </NextLink>
  );
});

export { Link };
