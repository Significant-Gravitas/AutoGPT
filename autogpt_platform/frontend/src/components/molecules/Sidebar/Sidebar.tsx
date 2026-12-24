"use client";

import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import * as React from "react";

import { Button } from "@/components/atoms/Button/Button";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
  TooltipPortal,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { useIsMobile } from "@/hooks/use-mobile";
import { cn } from "@/lib/utils";
import { SidebarLeftIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  parseSidebarCookie,
  parseSidebarWidthCookie,
  SIDEBAR_COOKIE_NAME,
  SIDEBAR_WIDTH_COOKIE_NAME,
} from "./sidebar-cookie";
import { SidebarResizeHandle } from "./SidebarResizeHandle";
import { SidebarResizeContext, useSidebarResize } from "./useSidebarResize";

const SIDEBAR_COOKIE_MAX_AGE = 60 * 60 * 24 * 365;
const SIDEBAR_WIDTH = "var(--shell-sidebar-width-default)";
const SIDEBAR_WIDTH_MOBILE = "var(--shell-sidebar-width-mobile)";
const SIDEBAR_WIDTH_ICON = "var(--shell-sidebar-width-collapsed)";
const SIDEBAR_KEYBOARD_SHORTCUT = "b";

interface SetOpenOptions {
  // False for the app's own collapses and restores: only the user's choice is remembered.
  persist?: boolean;
}

type SidebarContextProps = {
  state: "expanded" | "collapsed";
  open: boolean;
  setOpen: (open: boolean, options?: SetOpenOptions) => void;
  openMobile: boolean;
  setOpenMobile: (open: boolean) => void;
  isMobile: boolean;
  toggleSidebar: () => void;
};

const SidebarContext = React.createContext<SidebarContextProps | null>(null);

function useOptionalSidebar() {
  return React.useContext(SidebarContext);
}

function useSidebar() {
  const context = useOptionalSidebar();
  if (!context) {
    throw new Error("useSidebar must be used within a SidebarProvider.");
  }

  return context;
}

const SidebarProvider = React.forwardRef<
  HTMLDivElement,
  React.ComponentProps<"div"> & {
    defaultOpen?: boolean;
    open?: boolean;
    onOpenChange?: (open: boolean) => void;
    // Remember the open state in a cookie; `getPersistedSidebarOpen` reads it back.
    persistState?: boolean;
    // Let the user drag the sidebar's edge to set its width; under the snap
    // width it settles to the icon rail. `SidebarRail` becomes the handle.
    resizable?: boolean;
    // The width to start at, in pixels: the user's last one.
    defaultWidth?: number;
  }
>(
  (
    {
      defaultOpen = true,
      open: openProp,
      onOpenChange: setOpenProp,
      persistState = false,
      resizable = false,
      defaultWidth,
      className,
      style,
      children,
      ...props
    },
    ref,
  ) => {
    const isMobile = useIsMobile();
    const [openMobile, setOpenMobile] = React.useState(false);

    // This is the internal state of the sidebar.
    // We use openProp and setOpenProp for control from outside the component.
    const [_open, _setOpen] = React.useState(defaultOpen);
    const open = openProp ?? _open;
    const setOpen = React.useCallback(
      (
        value: boolean | ((value: boolean) => boolean),
        { persist = true }: SetOpenOptions = {},
      ) => {
        const openState = typeof value === "function" ? value(open) : value;
        if (setOpenProp) {
          setOpenProp(openState);
        } else {
          _setOpen(openState);
        }

        if (persistState && persist) {
          document.cookie = `${SIDEBAR_COOKIE_NAME}=${openState}; path=/; max-age=${SIDEBAR_COOKIE_MAX_AGE}`;
        }
      },
      [setOpenProp, open, persistState],
    );

    // Helper to toggle the sidebar.
    const toggleSidebar = React.useCallback(() => {
      return isMobile
        ? setOpenMobile((open) => !open)
        : setOpen((open) => !open);
    }, [isMobile, setOpen, setOpenMobile]);

    // Adds a keyboard shortcut to toggle the sidebar.
    React.useEffect(() => {
      const handleKeyDown = (event: KeyboardEvent) => {
        if (
          event.key === SIDEBAR_KEYBOARD_SHORTCUT &&
          (event.metaKey || event.ctrlKey)
        ) {
          event.preventDefault();
          toggleSidebar();
        }
      };

      window.addEventListener("keydown", handleKeyDown);
      return () => window.removeEventListener("keydown", handleKeyDown);
    }, [toggleSidebar]);

    const resize = useSidebarResize({
      enabled: resizable && !isMobile,
      open,
      setOpen,
      toggle: toggleSidebar,
      defaultWidth,
    });

    function setWrapperRef(node: HTMLDivElement | null) {
      resize.wrapperRef.current = node;
      // A callback ref may hand back its own cleanup; pass it on to React.
      if (typeof ref === "function") return ref(node);
      if (ref) ref.current = node;
    }

    const providedWidth =
      (style as Record<string, string | undefined> | undefined)?.[
        "--sidebar-width"
      ] ?? SIDEBAR_WIDTH;

    // We add a state so that we can do data-state="expanded" or "collapsed".
    // This makes it easier to style the sidebar with Tailwind classes.
    const state = resize.isShownOpen ? "expanded" : "collapsed";

    const contextValue = React.useMemo<SidebarContextProps>(
      () => ({
        state,
        open,
        setOpen,
        isMobile,
        openMobile,
        setOpenMobile,
        toggleSidebar,
      }),
      [
        state,
        open,
        setOpen,
        isMobile,
        openMobile,
        setOpenMobile,
        toggleSidebar,
      ],
    );

    return (
      <SidebarContext.Provider value={contextValue}>
        <SidebarResizeContext.Provider value={resize.context}>
          <TooltipProvider delayDuration={0}>
            <div
              data-slot="sidebar-wrapper"
              data-resizing={resize.isResizing}
              style={
                {
                  ...style,
                  "--sidebar-width": resize.widthStyle ?? providedWidth,
                  "--sidebar-width-icon":
                    resize.railWidthStyle ?? SIDEBAR_WIDTH_ICON,
                  "--sidebar-label-opacity": resize.labelOpacity,
                } as React.CSSProperties
              }
              className={cn(
                "group/sidebar-wrapper flex min-h-svh w-full has-[[data-variant=inset]]:bg-surface-muted data-[resizing=true]:cursor-col-resize data-[resizing=true]:select-none",
                className,
              )}
              ref={setWrapperRef}
              {...props}
            >
              {children}
            </div>
          </TooltipProvider>
        </SidebarResizeContext.Provider>
      </SidebarContext.Provider>
    );
  },
);
SidebarProvider.displayName = "SidebarProvider";

// The browser's copy of the cookie; undefined on the server.
function getPersistedSidebarOpen(): boolean | undefined {
  if (typeof document === "undefined") return undefined;
  return parseSidebarCookie(
    document.cookie
      .split("; ")
      .find((cookie) => cookie.startsWith(`${SIDEBAR_COOKIE_NAME}=`))
      ?.slice(SIDEBAR_COOKIE_NAME.length + 1),
  );
}

// The browser's copy of the dragged width; undefined on the server.
function getPersistedSidebarWidth(): number | undefined {
  if (typeof document === "undefined") return undefined;
  return parseSidebarWidthCookie(
    document.cookie
      .split("; ")
      .find((cookie) => cookie.startsWith(`${SIDEBAR_WIDTH_COOKIE_NAME}=`))
      ?.slice(SIDEBAR_WIDTH_COOKIE_NAME.length + 1),
  );
}

// next/link has already called preventDefault by the time this runs, so the
// modifier keys are what tell a same-tab navigation apart.
function isSameTabLinkClick(event: React.MouseEvent<HTMLElement>) {
  if (!(event.target instanceof Element)) return false;
  if (event.button !== 0) return false;
  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
    return false;
  }
  const link = event.target.closest("a[href]");
  if (!link) return false;
  return (
    link.getAttribute("target") !== "_blank" && !link.hasAttribute("download")
  );
}

const Sidebar = React.forwardRef<
  HTMLDivElement,
  React.ComponentProps<"div"> & {
    side?: "left" | "right";
    variant?: "sidebar" | "floating" | "inset";
    collapsible?: "offcanvas" | "icon" | "none";
  }
>(
  (
    {
      side = "left",
      variant = "sidebar",
      collapsible = "offcanvas",
      className,
      children,
      ...props
    },
    ref,
  ) => {
    const { isMobile, state, openMobile, setOpenMobile } = useSidebar();

    function handleLinkClick(event: React.MouseEvent<HTMLDivElement>) {
      if (isSameTabLinkClick(event)) setOpenMobile(false);
    }

    if (collapsible === "none") {
      return (
        <div
          data-slot="sidebar"
          className={cn(
            "flex h-full w-(--sidebar-width) flex-col bg-shell text-foreground-base",
            className,
          )}
          ref={ref}
          {...props}
        >
          {children}
        </div>
      );
    }

    if (isMobile) {
      return (
        <Sheet open={openMobile} onOpenChange={setOpenMobile} {...props}>
          <SheetContent
            data-slot="sidebar"
            data-sidebar="sidebar"
            data-mobile="true"
            tabIndex={-1}
            // The default sheet eases in over 500ms, which lags behind the
            // tap; a drawer curve that starts fast keeps up with the finger.
            // oxlint-disable-next-line design-system/no-arbitrary-values -- reads the drawer easing token; the ease-drawer class would lose to the sheet's ease-in-out, which comes later in the stylesheet
            className="w-(--sidebar-width) bg-shell p-0 text-foreground-base outline-none [animation-timing-function:var(--ease-drawer)] data-[state=closed]:duration-200 data-[state=open]:duration-300 [&>button]:hidden"
            style={
              {
                "--sidebar-width": SIDEBAR_WIDTH_MOBILE,
              } as React.CSSProperties
            }
            side={side}
            // Radix focuses the first control on open, which is the search
            // button: it shows its focus ring and tooltip. Focus the panel
            // itself so the focus trap still holds.
            onOpenAutoFocus={(event) => {
              event.preventDefault();
              (event.currentTarget as HTMLElement).focus();
            }}
            // The sheet covers the page, so a link that navigates in this
            // tab closes it on the way.
            onClick={handleLinkClick}
          >
            <SheetHeader className="sr-only">
              <SheetTitle>Sidebar</SheetTitle>
              <SheetDescription>Displays the mobile sidebar.</SheetDescription>
            </SheetHeader>
            <div className="flex h-full w-full flex-col">{children}</div>
          </SheetContent>
        </Sheet>
      );
    }

    return (
      <div
        ref={ref}
        data-slot="sidebar"
        className="group peer hidden text-foreground-base md:block"
        data-state={state}
        data-collapsible={state === "collapsed" ? collapsible : ""}
        data-variant={variant}
        data-side={side}
      >
        {/* This is what handles the sidebar gap on desktop */}
        <div
          className={cn(
            "relative w-(--sidebar-width) bg-transparent transition-[width] duration-slower ease-out group-data-[resizing=true]/sidebar-wrapper:transition-none motion-reduce:transition-none",
            "group-data-[collapsible=offcanvas]:w-0",
            "group-data-[side=right]:rotate-180",
            variant === "floating" || variant === "inset"
              ? "group-data-[collapsible=icon]:w-[calc(var(--sidebar-width-icon)_+_theme(spacing.4))]"
              : "group-data-[collapsible=icon]:w-(--sidebar-width-icon)",
          )}
        />
        <div
          className={cn(
            "fixed inset-y-0 z-raised hidden h-svh w-(--sidebar-width) transition-[left,right,width] duration-slower ease-out group-data-[resizing=true]/sidebar-wrapper:transition-none motion-reduce:transition-none md:flex",
            side === "left"
              ? "left-0 group-data-[collapsible=offcanvas]:left-[calc(var(--sidebar-width)*-1)]"
              : "right-0 group-data-[collapsible=offcanvas]:right-[calc(var(--sidebar-width)*-1)]",
            // Adjust the padding for floating and inset variants.
            variant === "floating" || variant === "inset"
              ? "p-2 group-data-[collapsible=icon]:w-[calc(var(--sidebar-width-icon)_+_theme(spacing.4)_+2px)]"
              : "group-data-[collapsible=icon]:w-(--sidebar-width-icon) group-data-[side=left]:border-r group-data-[side=right]:border-l",
            className,
          )}
          {...props}
        >
          <div
            data-sidebar="sidebar"
            className="flex h-full w-full flex-col bg-shell group-data-[variant=floating]:rounded-lg group-data-[variant=floating]:border group-data-[variant=floating]:border-border-base group-data-[variant=floating]:shadow"
          >
            {children}
          </div>
        </div>
      </div>
    );
  },
);
Sidebar.displayName = "Sidebar";

const SidebarTrigger = React.forwardRef<
  HTMLButtonElement,
  React.ButtonHTMLAttributes<HTMLButtonElement>
>(({ className, onClick }, ref) => {
  const { toggleSidebar } = useSidebar();

  return (
    <Button
      ref={ref}
      data-sidebar="trigger"
      variant="compact-ghost"
      size="compact-icon"
      className={className}
      onClick={(event) => {
        onClick?.(event);
        toggleSidebar();
      }}
    >
      <Icon icon={SidebarLeftIcon} className="!size-5" />
      <span className="sr-only">Toggle Sidebar</span>
    </Button>
  );
});
SidebarTrigger.displayName = "SidebarTrigger";

const SidebarRail = React.forwardRef<
  HTMLButtonElement,
  React.ComponentProps<"button">
>(({ className, ...props }, ref) => {
  const { toggleSidebar } = useSidebar();
  const resize = React.useContext(SidebarResizeContext);

  if (resize) {
    return (
      <SidebarResizeHandle
        resize={resize}
        toggle={toggleSidebar}
        className={className}
      />
    );
  }

  return (
    <button
      ref={ref}
      data-sidebar="rail"
      aria-label="Toggle Sidebar"
      tabIndex={-1}
      onClick={toggleSidebar}
      title="Toggle Sidebar"
      className={cn(
        "absolute inset-y-0 z-sticky hidden w-4 -translate-x-1/2 transition-all ease-linear group-data-[side=left]:-right-4 group-data-[side=right]:left-0 after:absolute after:inset-y-0 after:left-1/2 after:w-[2px] hover:after:bg-border-base sm:flex",
        "[[data-side=left]_&]:cursor-w-resize [[data-side=right]_&]:cursor-e-resize",
        "[[data-side=left][data-state=collapsed]_&]:cursor-e-resize [[data-side=right][data-state=collapsed]_&]:cursor-w-resize",
        "group-data-[collapsible=offcanvas]:translate-x-0 group-data-[collapsible=offcanvas]:after:left-full group-data-[collapsible=offcanvas]:hover:bg-surface-muted",
        "[[data-side=left][data-collapsible=offcanvas]_&]:-right-2",
        "[[data-side=right][data-collapsible=offcanvas]_&]:-left-2",
        className,
      )}
      {...props}
    />
  );
});
SidebarRail.displayName = "SidebarRail";

const SidebarInset = React.forwardRef<
  HTMLDivElement,
  React.ComponentProps<"main"> & {
    /** `muted`: the page's grey behind cards, instead of white. */
    surface?: "muted";
  }
>(({ className, surface, ...props }, ref) => {
  return (
    <main
      ref={ref}
      className={cn(
        // min-w-0 lets the inset shrink to the space next to the sidebar;
        // without it, min-width:auto sizes it to its content and fixed-width
        // panels (e.g. the copilot artifact panel) push the page past the
        // viewport instead of shrinking.
        "relative flex w-full min-w-0 flex-1 flex-col bg-surface",
        "md:peer-data-[variant=inset]:m-2 md:peer-data-[variant=inset]:ml-0 md:peer-data-[variant=inset]:rounded-xl md:peer-data-[variant=inset]:shadow md:peer-data-[state=collapsed]:peer-data-[variant=inset]:ml-2",
        surface === "muted" && "bg-canvas",
        className,
      )}
      {...props}
    />
  );
});
SidebarInset.displayName = "SidebarInset";

// `surface="muted"`: the sidebar's own grey, for a header or footer pinned
// over the list scrolling under it. `divided`: a rule above the footer.
interface EdgeProps extends React.ComponentProps<"div"> {
  surface?: "muted";
}

const SidebarHeader = React.forwardRef<HTMLDivElement, EdgeProps>(
  ({ className, surface, ...props }, ref) => {
    return (
      <div
        ref={ref}
        data-sidebar="header"
        className={cn(
          "flex flex-col gap-2 p-2",
          surface === "muted" && "bg-shell",
          className,
        )}
        {...props}
      />
    );
  },
);
SidebarHeader.displayName = "SidebarHeader";

const SidebarFooter = React.forwardRef<
  HTMLDivElement,
  EdgeProps & { divided?: boolean }
>(({ className, surface, divided = false, ...props }, ref) => {
  return (
    <div
      ref={ref}
      data-sidebar="footer"
      className={cn(
        "flex flex-col gap-2 p-2",
        divided && "border-t border-border-base",
        surface === "muted" && "bg-shell",
        className,
      )}
      {...props}
    />
  );
});
SidebarFooter.displayName = "SidebarFooter";

const SidebarContent = React.forwardRef<
  HTMLDivElement,
  React.ComponentProps<"div">
>(({ className, ...props }, ref) => {
  return (
    <div
      ref={ref}
      data-sidebar="content"
      className={cn(
        "flex min-h-0 flex-1 flex-col gap-2 overflow-auto group-data-[collapsible=icon]:overflow-hidden",
        className,
      )}
      {...props}
    />
  );
});
SidebarContent.displayName = "SidebarContent";

const SidebarGroup = React.forwardRef<
  HTMLDivElement,
  React.ComponentProps<"div"> & {
    /** `tight`: 4px above and below, for the app sidebar's stacked groups. */
    spacing?: "tight";
  }
>(({ className, spacing, ...props }, ref) => {
  return (
    <div
      ref={ref}
      data-sidebar="group"
      className={cn(
        "relative flex w-full min-w-0 flex-col p-2",
        spacing === "tight" && "py-1",
        className,
      )}
      {...props}
    />
  );
});
SidebarGroup.displayName = "SidebarGroup";

const SidebarGroupLabel = React.forwardRef<
  HTMLDivElement,
  React.ComponentProps<"div"> & { asChild?: boolean }
>(({ className, asChild = false, ...props }, ref) => {
  const Comp = asChild ? Slot : "div";

  return (
    <Comp
      ref={ref}
      data-sidebar="group-label"
      className={cn(
        "flex h-8 shrink-0 items-center rounded-md px-2 text-caption leading-4 font-medium text-foreground-emphasis/70 opacity-(--sidebar-label-opacity) ring-info transition-[margin] duration-slower ease-out outline-none focus-visible:ring-2 motion-reduce:transition-none [&>svg]:size-4 [&>svg]:shrink-0",
        "group-data-[collapsible=icon]:-mt-8 group-data-[collapsible=icon]:opacity-0",
        className,
      )}
      {...props}
    />
  );
});
SidebarGroupLabel.displayName = "SidebarGroupLabel";

const SidebarGroupAction = React.forwardRef<
  HTMLButtonElement,
  React.ComponentProps<"button"> & { asChild?: boolean }
>(({ className, asChild = false, ...props }, ref) => {
  const Comp = asChild ? Slot : "button";

  return (
    <Comp
      ref={ref}
      data-sidebar="group-action"
      className={cn(
        "absolute top-3.5 right-3 flex aspect-square w-5 items-center justify-center rounded-md p-0 text-foreground-emphasis ring-info transition-transform outline-none hover:bg-surface-hover hover:text-foreground-strong focus-visible:ring-2 [&>svg]:size-4 [&>svg]:shrink-0",
        // Increases the hit area of the button on mobile.
        "after:absolute after:-inset-2 md:after:hidden",
        "group-data-[collapsible=icon]:hidden",
        className,
      )}
      {...props}
    />
  );
});
SidebarGroupAction.displayName = "SidebarGroupAction";

const SidebarGroupContent = React.forwardRef<
  HTMLDivElement,
  React.ComponentProps<"div">
>(({ className, ...props }, ref) => (
  <div
    ref={ref}
    data-sidebar="group-content"
    className={cn("w-full text-body leading-5", className)}
    {...props}
  />
));
SidebarGroupContent.displayName = "SidebarGroupContent";

const SidebarMenu = React.forwardRef<
  HTMLUListElement,
  React.ComponentProps<"ul">
>(({ className, ...props }, ref) => (
  <ul
    ref={ref}
    data-sidebar="menu"
    className={cn("flex w-full min-w-0 flex-col gap-1", className)}
    {...props}
  />
));
SidebarMenu.displayName = "SidebarMenu";

const SidebarMenuItem = React.forwardRef<
  HTMLLIElement,
  React.ComponentProps<"li">
>(({ className, ...props }, ref) => (
  <li
    ref={ref}
    data-sidebar="menu-item"
    className={cn("group/menu-item relative", className)}
    {...props}
  />
));
SidebarMenuItem.displayName = "SidebarMenuItem";

const sidebarMenuButtonVariants = cva(
  "peer/menu-button flex w-full items-center gap-2 overflow-hidden rounded-md p-2 text-left text-body leading-5 outline-none ring-info transition-[width,height,padding] hover:bg-surface-hover hover:text-foreground-strong focus-visible:ring-2 active:bg-surface-hover active:text-foreground-strong disabled:pointer-events-none disabled:opacity-50 group-has-[[data-sidebar=menu-action]]/menu-item:pr-8 aria-disabled:pointer-events-none aria-disabled:opacity-50 data-[active=true]:bg-surface-hover data-[active=true]:font-medium data-[active=true]:text-foreground-strong data-[state=open]:hover:bg-surface-hover data-[state=open]:hover:text-foreground-strong [&>span:last-child]:truncate [&>span:first-of-type]:opacity-(--sidebar-label-opacity) [&>span:first-of-type]:transition-opacity [&>span:first-of-type]:duration-fast group-data-[collapsible=icon]:[&>span:first-of-type]:opacity-0 group-data-[resizing=true]/sidebar-wrapper:[&>span:first-of-type]:transition-none [&>svg]:size-4 [&>svg]:shrink-0",
  {
    variants: {
      variant: {
        default:
          "hover:bg-surface-hover hover:text-foreground-strong group-data-[collapsible=icon]:!size-8 group-data-[collapsible=icon]:!p-2",
        outline:
          "bg-surface shadow-outline hover:bg-surface-hover hover:text-foreground-strong hover:shadow-surface-hover group-data-[collapsible=icon]:!size-8 group-data-[collapsible=icon]:!p-2",
        // The app sidebar's top-level links: rounder and roomier, with a
        // darker fill on the current page (see compoundVariants).
        nav: "hover:bg-surface-hover hover:text-foreground-strong group-data-[collapsible=icon]:!size-8",
        // A chat in the sidebar's recent list: regular weight even when open,
        // a step larger on a phone with room for its menu button.
        chat: "hover:bg-surface-hover hover:text-foreground-strong group-data-[collapsible=icon]:!size-8 group-data-[collapsible=icon]:!p-2",
      },
      size: {
        default: "h-8 text-body leading-5",
        sm: "h-7 text-caption leading-4",
        lg: "h-12 text-body leading-5 group-data-[collapsible=icon]:!p-0",
      },
    },
    // After the size, whose height and padding the nav link replaces.
    compoundVariants: [
      {
        variant: "nav",
        class: [
          "h-auto rounded-lg px-2 py-1.5 pl-3 font-normal data-[active=true]:font-normal group-data-[collapsible=icon]:justify-center group-data-[collapsible=icon]:gap-0 group-data-[collapsible=icon]:!p-0 group-data-[collapsible=icon]:[&>span]:w-0 hover:!bg-shell-active [&>svg]:size-4 group-data-[collapsible=icon]:[&>svg]:size-4.5 max-md:gap-3 max-md:py-2.5 max-md:text-body-lg max-md:[&>svg]:size-5",
          // Hovered and current look the same: the darker fill.
          "data-[active=true]:!bg-shell-active data-[active=true]:hover:!bg-shell-active",
        ],
      },
      {
        variant: "chat",
        class: [
          "font-normal hover:!bg-shell-hover data-[active=true]:!bg-shell-hover data-[active=true]:font-normal max-md:!pr-11 max-md:text-body-md max-md:leading-5",
          // The title runs to the row's edge; room for the menu button is
          // made only while the row is hovered, focused or its menu is open.
          "md:!pr-2 md:group-focus-within/menu-item:!pr-8 md:group-hover/menu-item:!pr-8 md:group-has-[[data-state=open]]/menu-item:!pr-8",
        ],
      },
    ],
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  },
);

const SidebarMenuButton = React.forwardRef<
  HTMLButtonElement,
  React.ComponentProps<"button"> & {
    asChild?: boolean;
    isActive?: boolean;
    tooltip?: string | React.ComponentProps<typeof TooltipContent>;
  } & VariantProps<typeof sidebarMenuButtonVariants>
>(
  (
    {
      asChild = false,
      isActive = false,
      variant = "default",
      size = "default",
      tooltip,
      className,
      ...props
    },
    ref,
  ) => {
    const Comp = asChild ? Slot : "button";
    const { isMobile, state } = useSidebar();

    const button = (
      <Comp
        ref={ref}
        data-sidebar="menu-button"
        data-size={size}
        data-active={isActive}
        className={cn(sidebarMenuButtonVariants({ variant, size }), className)}
        {...props}
      />
    );

    // Tooltips never show on mobile, and mounting one per chat slows every
    // opening of the sheet.
    if (!tooltip || isMobile) {
      return button;
    }

    if (typeof tooltip === "string") {
      tooltip = {
        children: tooltip,
      };
    }

    return (
      <Tooltip inheritDelay>
        <TooltipTrigger asChild>{button}</TooltipTrigger>
        <TooltipPortal>
          <TooltipContent
            side="right"
            align="center"
            hidden={state !== "collapsed" || isMobile}
            {...tooltip}
          />
        </TooltipPortal>
      </Tooltip>
    );
  },
);
SidebarMenuButton.displayName = "SidebarMenuButton";

const SidebarMenuAction = React.forwardRef<
  HTMLButtonElement,
  React.ComponentProps<"button"> & {
    asChild?: boolean;
    showOnHover?: boolean;
  }
>(({ className, asChild = false, showOnHover = false, ...props }, ref) => {
  const Comp = asChild ? Slot : "button";

  return (
    <Comp
      ref={ref}
      data-sidebar="menu-action"
      className={cn(
        "absolute top-1.5 right-1 flex aspect-square w-5 items-center justify-center rounded-md p-0 text-foreground-emphasis ring-info transition-transform outline-none peer-hover/menu-button:text-foreground-strong hover:bg-surface-hover hover:text-foreground-strong focus-visible:ring-2 [&>svg]:size-4 [&>svg]:shrink-0",
        // Increases the hit area of the button on mobile.
        "after:absolute after:-inset-2 md:after:hidden",
        "peer-data-[size=sm]/menu-button:top-1",
        "peer-data-[size=default]/menu-button:top-1.5",
        "peer-data-[size=lg]/menu-button:top-2.5",
        "group-data-[collapsible=icon]:hidden",
        showOnHover &&
          "group-focus-within/menu-item:opacity-100 group-hover/menu-item:opacity-100 peer-data-[active=true]/menu-button:text-foreground-strong data-[state=open]:opacity-100 md:opacity-0",
        className,
      )}
      {...props}
    />
  );
});
SidebarMenuAction.displayName = "SidebarMenuAction";

const SidebarMenuBadge = React.forwardRef<
  HTMLDivElement,
  React.ComponentProps<"div">
>(({ className, ...props }, ref) => (
  <div
    ref={ref}
    data-sidebar="menu-badge"
    className={cn(
      "pointer-events-none absolute right-1 flex h-5 min-w-5 items-center justify-center rounded-md px-1 text-caption leading-4 font-medium text-foreground-emphasis tabular-nums select-none",
      "peer-hover/menu-button:text-foreground-strong peer-data-[active=true]/menu-button:text-foreground-strong",
      "peer-data-[size=sm]/menu-button:top-1",
      "peer-data-[size=default]/menu-button:top-1.5",
      "peer-data-[size=lg]/menu-button:top-2.5",
      "group-data-[collapsible=icon]:hidden",
      className,
    )}
    {...props}
  />
));
SidebarMenuBadge.displayName = "SidebarMenuBadge";

const SidebarMenuSub = React.forwardRef<
  HTMLUListElement,
  React.ComponentProps<"ul">
>(({ className, ...props }, ref) => (
  <ul
    ref={ref}
    data-sidebar="menu-sub"
    className={cn(
      "mx-3.5 flex min-w-0 translate-x-px flex-col gap-1 border-l border-border-base px-2.5 py-0.5",
      "group-data-[collapsible=icon]:hidden",
      className,
    )}
    {...props}
  />
));
SidebarMenuSub.displayName = "SidebarMenuSub";

const SidebarMenuSubItem = React.forwardRef<
  HTMLLIElement,
  React.ComponentProps<"li">
>(({ ...props }, ref) => <li ref={ref} {...props} />);
SidebarMenuSubItem.displayName = "SidebarMenuSubItem";

const SidebarMenuSubButton = React.forwardRef<
  HTMLAnchorElement,
  React.ComponentProps<"a"> & {
    asChild?: boolean;
    size?: "sm" | "md";
    isActive?: boolean;
  }
>(({ asChild = false, size = "md", isActive, className, ...props }, ref) => {
  const Comp = asChild ? Slot : "a";

  return (
    <Comp
      ref={ref}
      data-sidebar="menu-sub-button"
      data-size={size}
      data-active={isActive}
      className={cn(
        "flex h-7 min-w-0 -translate-x-px items-center gap-2 overflow-hidden rounded-md px-2 text-foreground-emphasis ring-info outline-none hover:bg-surface-hover hover:text-foreground-strong focus-visible:ring-2 active:bg-surface-hover active:text-foreground-strong disabled:pointer-events-none disabled:opacity-50 aria-disabled:pointer-events-none aria-disabled:opacity-50 [&>span:last-child]:truncate [&>svg]:size-4 [&>svg]:shrink-0 [&>svg]:text-foreground-strong",
        "data-[active=true]:bg-surface-hover data-[active=true]:text-foreground-strong",
        size === "sm" && "text-caption leading-4",
        size === "md" && "text-body leading-5",
        "group-data-[collapsible=icon]:hidden",
        className,
      )}
      {...props}
    />
  );
});
SidebarMenuSubButton.displayName = "SidebarMenuSubButton";

export {
  getPersistedSidebarOpen,
  getPersistedSidebarWidth,
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupAction,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuAction,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarMenuSub,
  SidebarMenuSubButton,
  SidebarMenuSubItem,
  SidebarProvider,
  SidebarRail,
  SidebarTrigger,
  useOptionalSidebar,
  useSidebar,
};
