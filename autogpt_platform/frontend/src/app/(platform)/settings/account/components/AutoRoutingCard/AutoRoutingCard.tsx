"use client";

import { motion, useReducedMotion } from "framer-motion";

import { Switch } from "@/components/atoms/Switch/Switch";
import { Text } from "@/components/atoms/Text/Text";
import { duration, ease } from "@/components/styles/motion";
import { useAutoRoutingSetting } from "@/services/auto-routing/useAutoRoutingSetting";

interface Props {
  index?: number;
}

export function AutoRoutingCard({ index = 0 }: Props) {
  const reduceMotion = useReducedMotion();
  const { isAvailable, isEnabled, isSaving, setEnabled } =
    useAutoRoutingSetting();

  if (!isAvailable) return null;

  return (
    <motion.section
      initial={reduceMotion ? false : { opacity: 0, y: 12 }}
      animate={reduceMotion ? undefined : { opacity: 1, y: 0 }}
      transition={
        reduceMotion
          ? undefined
          : {
              duration: duration.slow,
              ease: ease.emphasized,
              delay: 0.04 + index * 0.05,
            }
      }
      className="flex w-full flex-col"
    >
      <div className="flex items-center justify-between gap-4 rounded-large border border-border-base bg-surface px-4 py-4 shadow-message-table">
        <div className="flex min-w-0 flex-col gap-0.5">
          <Text variant="body" weight="medium" as="span">
            Automatic routing
          </Text>
          <Text variant="small" as="span" tone="muted">
            When you start a new chat with Otto, send it to the expert on your
            team it fits best. Turn this off to keep every new chat with Otto.
          </Text>
        </div>

        <Switch
          checked={isEnabled}
          disabled={isSaving}
          onCheckedChange={(enabled) => void setEnabled(enabled)}
          aria-label="Automatic routing"
        />
      </div>
    </motion.section>
  );
}
