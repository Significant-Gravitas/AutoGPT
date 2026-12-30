"use client";

import { motion, useReducedMotion } from "framer-motion";
import Link from "next/link";
import { ArrowLeft02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import {
  SectionNavItem,
  SectionNavOwner,
  type SectionNavGroup,
} from "./SectionNavItem";
import { duration, ease } from "@/components/styles/motion";

interface Props {
  groups: SectionNavGroup[];
  className: string;
}

export function SectionSidebar({ groups, className }: Props) {
  const reduceMotion = useReducedMotion();

  const container = {
    hidden: {},
    show: {
      transition: {
        staggerChildren: reduceMotion ? 0 : 0.04,
        delayChildren: 0.08,
      },
    },
  };

  return (
    <motion.aside
      initial={reduceMotion ? { opacity: 0 } : { opacity: 0, x: -10 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ duration: duration.base, ease: ease.out }}
      className={cn(
        "hidden h-full shrink-0 overflow-y-auto border-r border-border-base bg-surface-muted px-2.5 pt-3 md:block",
        className,
      )}
    >
      <Link
        href="/copilot"
        aria-label="Back to home"
        className="mb-[16px] flex w-fit items-center gap-2 rounded-lg px-4 py-1 text-foreground-body transition-colors hover:text-foreground-base"
      >
        <Icon icon={ArrowLeft02Icon} size={16} />
        <Text variant="body" as="span" weight="medium">
          Back
        </Text>
      </Link>
      <motion.nav
        variants={container}
        initial="hidden"
        animate="show"
        className="flex flex-col gap-4"
      >
        {groups.map(({ owner, items }) => (
          <div
            key={owner?.name ?? ""}
            role={owner ? "group" : undefined}
            aria-label={owner?.name}
            className="flex flex-col items-start gap-2"
          >
            <SectionNavOwner owner={owner} />
            {items.map((item) => (
              <SectionNavItem
                key={item.href}
                item={item}
                isActive={item.isActive}
              />
            ))}
          </div>
        ))}
      </motion.nav>
    </motion.aside>
  );
}
