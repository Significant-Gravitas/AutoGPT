"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import {
  Sidebar,
  SidebarContent,
  SidebarGroup,
  SidebarGroupContent,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarRail,
  useSidebar,
} from "@/components/molecules/Sidebar/Sidebar";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { isEditableElement } from "@/lib/platform";
import {
  AddTeamIcon,
  FlowIcon,
  Folder01Icon,
  GridViewIcon,
  Home03Icon,
  Store01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { tourTarget, type TourTarget } from "@/lib/tour-targets";
import { motion, useReducedMotion } from "framer-motion";
import Link, { useLinkStatus } from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { ComponentProps, ReactNode, useEffect } from "react";
import { getSidebarItemVariants, sidebarContainerVariants } from "./animations";
import { AppSidebarHeader } from "./components/AppSidebarHeader/AppSidebarHeader";
import { ChatsNavSection } from "./components/ChatsNavSection/ChatsNavSection";
import { CollapsibleNavGroup } from "./components/CollapsibleNavGroup/CollapsibleNavGroup";
import { ShortcutHint } from "./components/ShortcutHint/ShortcutHint";
import { SidebarUserActions } from "./components/SidebarUserActions/SidebarUserActions";

import { useTranslations } from "next-intl";
import { LanguageSwitcher } from "@/components/molecules/LanguageSwitcher/LanguageSwitcher";

type NavLink = {
  /** Translation key under `sidebar`. */
  key: string;
  href: string;
  icon: IconSvgElement;
  /** Pointed at by the first-run walkthrough. */
  tourTarget?: TourTarget;
};

const MAIN_LINKS: NavLink[] = [
  { key: "workflows", href: "/library", icon: GridViewIcon },
  { key: "marketplace", href: "/marketplace", icon: Store01Icon },
  { key: "build", href: "/build", icon: FlowIcon },
];

const WORKSPACE_LINKS: NavLink[] = [
  {
    key: "files",
    href: "/artifacts",
    icon: Folder01Icon,
    tourTarget: "files",
  },
];

function isLinkActive(pathname: string | null, href: string) {
  if (!pathname) return false;
  return pathname === href || pathname.startsWith(`${href}/`);
}

// Rendered inside the <Link>, so useLinkStatus reports that link's pending
// navigation — show a spinner until the destination page is reached.
function NavLinkLoader() {
  const { pending } = useLinkStatus();

  if (!pending) return null;

  return (
    <LoadingSpinner
      size="small"
      tone="emphasis-soft"
      className="ml-auto !size-4 shrink-0 group-data-[collapsible=icon]:!size-4.5"
    />
  );
}

function HomeIcon() {
  const { pending } = useLinkStatus();

  if (pending) {
    return (
      <LoadingSpinner
        size="small"
        tone="emphasis-soft"
        className="!size-4 shrink-0 group-data-[collapsible=icon]:!size-4.5"
      />
    );
  }

  return (
    <Icon
      icon={Home03Icon}
      tone="emphasis-soft"
      className="size-4 group-data-[collapsible=icon]:size-4.5"
    />
  );
}

function HomeItem() {
  const t = useTranslations("sidebar");
  const pathname = usePathname();

  return (
    <SidebarMenuItem>
      <SidebarMenuButton
        asChild
        tooltip={t("home")}
        isActive={isLinkActive(pathname, "/home")}
        variant="nav"
      >
        <Link href="/home">
          <HomeIcon />
          <span className="truncate">{t("home")}</span>
          <ShortcutHint letter="O" />
        </Link>
      </SidebarMenuButton>
    </SidebarMenuItem>
  );
}

interface NavItemProps {
  link: NavLink;
}

function NavItem({ link }: NavItemProps) {
  const t = useTranslations("sidebar");
  const pathname = usePathname();

  return (
    <SidebarMenuItem {...(link.tourTarget && tourTarget(link.tourTarget))}>
      <SidebarMenuButton
        asChild
        tooltip={t(link.key)}
        isActive={isLinkActive(pathname, link.href)}
        variant="nav"
      >
        <Link href={link.href}>
          <Icon
            icon={link.icon}
            tone="emphasis-soft"
            className="size-4 group-data-[collapsible=icon]:size-4.5"
          />
          <span className="truncate">{t(link.key)}</span>
          <NavLinkLoader />
        </Link>
      </SidebarMenuButton>
    </SidebarMenuItem>
  );
}

function NavMenu({
  links,
  leading,
}: {
  links: NavLink[];
  leading?: ReactNode;
}) {
  return (
    <SidebarMenu>
      {leading}
      {links.map((link) => (
        <NavItem key={link.href} link={link} />
      ))}
    </SidebarMenu>
  );
}

type Props = ComponentProps<typeof Sidebar>;

export function AppSidebar(props: Props) {
  const t = useTranslations("sidebar");
  const { isLoggedIn } = useAuth();
  const reduceMotion = useReducedMotion();
  const { isMobile } = useSidebar();
  const itemVariants = getSidebarItemVariants(!!reduceMotion);
  const router = useRouter();

  const mainLinks = MAIN_LINKS.filter((link) => link.href !== "/library");

  const workspaceLinks = [
    {
      key: "team",
      href: "/team",
      icon: AddTeamIcon,
      tourTarget: "team" as const,
    },
    ...WORKSPACE_LINKS,
  ];

  useEffect(() => {
    function handleNewTaskShortcut(event: KeyboardEvent) {
      if (event.repeat) return;
      if (!event.key || event.key.toLocaleLowerCase() !== "o") return;
      if (!event.metaKey && !event.ctrlKey) return;
      if (!event.shiftKey) return;
      if (isEditableElement(document.activeElement)) return;
      event.preventDefault();
      router.push("/home");
    }

    document.addEventListener("keydown", handleNewTaskShortcut);
    return () => document.removeEventListener("keydown", handleNewTaskShortcut);
  }, [router]);

  return (
    <Sidebar collapsible="icon" {...props}>
      <SidebarContent className="scroll-py-16 [scrollbar-width:none] gap-0 overflow-x-hidden overflow-y-auto overscroll-contain [-ms-overflow-style:none] group-data-[collapsible=icon]:scroll-pt-24 group-data-[collapsible=icon]:overflow-y-auto [&::-webkit-scrollbar]:hidden">
        <AppSidebarHeader />

        <motion.div
          variants={sidebarContainerVariants}
          // On mobile the sheet's slide is the entrance; a blurred stagger on
          // top of it delays the items and costs frames on phones.
          initial={isMobile ? false : "hidden"}
          animate="show"
          className="flex shrink-0 flex-col gap-2"
        >
          <motion.div variants={itemVariants}>
            <SidebarGroup spacing="tight" className="mt-0">
              <SidebarGroupContent>
                <NavMenu links={mainLinks} leading={<HomeItem />} />
              </SidebarGroupContent>
            </SidebarGroup>
          </motion.div>

          {workspaceLinks.length > 0 ? (
            <motion.div variants={itemVariants} {...tourTarget("workspace")}>
              <CollapsibleNavGroup label={t("workspace")}>
                <NavMenu links={workspaceLinks} />
              </CollapsibleNavGroup>
            </motion.div>
          ) : null}

          {isLoggedIn && <ChatsNavSection itemVariants={itemVariants} />}

          <motion.div variants={itemVariants}>
            <LanguageSwitcher />
          </motion.div>
        </motion.div>

        <SidebarUserActions />
      </SidebarContent>

      <SidebarRail className="w-2 translate-x-0 group-data-[side=left]:-right-2 group-data-[side=right]:-left-2 after:left-0 group-data-[side=right]:after:right-0 group-data-[side=right]:after:left-auto sm:hidden md:flex" />
    </Sidebar>
  );
}
