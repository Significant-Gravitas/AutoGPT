import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import {
  Alert02Icon,
  CancelCircleIcon,
  InformationCircleIcon,
} from "@hugeicons/core-free-icons";
import { createIconComponent } from "@/components/atoms/Icon/Icon";

import { cn } from "@/lib/utils";

const alertVariants = cva(
  "relative w-full rounded-lg border border-border-base px-4 py-3 text-body leading-5 [&>svg]:absolute [&>svg]:left-4 [&>svg]:top-1/2 [&>svg]:-translate-y-1/2 [&>svg]:text-foreground-emphasis [&>svg~*]:pl-7",
  {
    variants: {
      variant: {
        default: "bg-surface text-foreground-emphasis [&>svg]:text-brand",
        warning:
          "bg-warning-surface border-warning-border text-foreground-emphasis [&>svg]:text-warning-foreground",
        error:
          "bg-error-surface border-error/40 text-foreground-emphasis [&>svg]:text-error",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  },
);

// `builder`: the builder's banners, on a node or over the canvas, rounder
// than one in the flow of a page.
const SHAPES = {
  builder: "rounded-xlarge",
} as const;

const variantIcons = {
  default: createIconComponent(InformationCircleIcon),
  warning: createIconComponent(Alert02Icon),
  error: createIconComponent(CancelCircleIcon),
} as const;

interface AlertProps
  extends
    React.HTMLAttributes<HTMLDivElement>,
    VariantProps<typeof alertVariants> {
  children: React.ReactNode;
  /** Override the default variant icon (e.g. a domain-specific icon). */
  icon?: React.ComponentType<{ className?: string }>;
  shape?: keyof typeof SHAPES;
}

const Alert = React.forwardRef<HTMLDivElement, AlertProps>(
  (
    { className, variant = "default", icon, shape, children, ...props },
    ref,
  ) => {
    const currentVariant = variant || "default";
    const IconComponent = icon ?? variantIcons[currentVariant];

    return (
      <div
        ref={ref}
        role="alert"
        data-slot="alert"
        className={cn(
          alertVariants({ variant: currentVariant }),
          shape && SHAPES[shape],
          className,
        )}
        {...props}
      >
        <IconComponent
          aria-hidden
          data-slot="alert-icon"
          className="h-[1.125rem] w-[1.125rem]"
        />
        {children}
      </div>
    );
  },
);
Alert.displayName = "Alert";

const AlertTitle = React.forwardRef<
  HTMLParagraphElement,
  React.HTMLAttributes<HTMLHeadingElement>
>(({ className, ...props }, ref) => (
  // TODO(tokens): no tracking role for tracking-tight (-0.025em).
  <h5
    ref={ref}
    data-slot="alert-title"
    className={cn("mb-1 leading-none font-medium tracking-tight", className)}
    {...props}
  />
));

AlertTitle.displayName = "AlertTitle";

const AlertDescription = React.forwardRef<
  HTMLParagraphElement,
  React.HTMLAttributes<HTMLParagraphElement>
>(({ className, ...props }, ref) => (
  <div
    ref={ref}
    data-slot="alert-description"
    className={cn("text-body leading-5 [&_p]:leading-relaxed", className)}
    {...props}
  />
));
AlertDescription.displayName = "AlertDescription";

export { Alert, AlertTitle, AlertDescription };
