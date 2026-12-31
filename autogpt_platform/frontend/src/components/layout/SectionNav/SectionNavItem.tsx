"use client";

import Link, { useLinkStatus } from "next/link";
import { motion, useReducedMotion, type Variants } from "framer-motion";
import { cn } from "@/lib/utils";
import { Text } from "@/components/atoms/Text/Text";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Icon as UIIcon } from "@/components/atoms/Icon/Icon";
import { ArrowUpRight01Icon } from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import type { ReactNode } from "react";
import { duration, ease } from "@/components/styles/motion";

export interface SectionNavLink {
  label: string;
  href: string;
  Icon: IconSvgElement;
  /** How many there are of what it leads to. */
  count?: number;
  /** What a phone shows beside the label instead: its list has the room. */
  answer?: string;
  /** It leaves the section. */
  isOutside?: boolean;
}

export interface SectionNavGroup {
  /** Whose pages these are, where a section has more than one owner. */
  owner?: { id: string; name: string; picture: ReactNode };
  items: (SectionNavLink & { isActive: boolean })[];
}

type Props = {
  item: SectionNavLink;
  isActive: boolean;
};

export function SectionNavOwner({
  owner,
}: {
  owner: SectionNavGroup["owner"];
}) {
  if (!owner) return null;
  return (
    <div className="flex h-[30px] w-full items-center gap-2 px-3">
      {owner.picture}
      <Text variant="small" as="span" tone="muted" className="min-w-0 truncate">
        {owner.name}
      </Text>
    </div>
  );
}

function NavItemContent({
  label,
  Icon,
  count,
  isOutside,
  isActive,
}: SectionNavLink & { isActive: boolean }) {
  const { pending } = useLinkStatus();

  return (
    <>
      <UIIcon icon={Icon} size={16} tone="base" />
      <Text
        variant="body"
        as="span"
        tone={isActive ? "base" : "body"}
        weight={isActive ? "medium" : "normal"}
        className="flex-1"
      >
        {label}
      </Text>
      {count === undefined ? null : (
        <Text variant="small" as="span" tone="muted">
          {count}
        </Text>
      )}
      {isOutside ? (
        <UIIcon icon={ArrowUpRight01Icon} size={14} tone="muted" />
      ) : null}
      {pending ? <LoadingSpinner size="small" /> : null}
    </>
  );
}

export function SectionNavItem({ item, isActive }: Props) {
  const reduceMotion = useReducedMotion();

  const variants: Variants = reduceMotion
    ? {
        hidden: { opacity: 0 },
        show: { opacity: 1, transition: { duration: duration.fast } },
      }
    : {
        hidden: { opacity: 0, x: -6 },
        show: {
          opacity: 1,
          x: 0,
          transition: {
            duration: duration.base,
            ease: ease.out,
          },
        },
      };

  return (
    <motion.div variants={variants} className="w-full">
      <Link
        href={item.href}
        aria-current={isActive ? "page" : undefined}
        className={cn(
          "flex h-[38px] w-full items-center gap-2 rounded-lg px-3 text-foreground-body transition-colors",
          isActive ? "bg-surface-hover" : "hover:bg-surface-hover/60",
        )}
      >
        <NavItemContent {...item} isActive={isActive} />
      </Link>
    </motion.div>
  );
}
