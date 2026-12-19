"use client";

import { motion, useReducedMotion } from "framer-motion";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { openConsentSettings } from "@/services/consent/consent";
import { useConsentManagerStatus } from "@/services/consent/useConsent";
import { duration, ease } from "@/components/styles/motion";

interface Props {
  index?: number;
}

export function CookieSettingsCard({ index = 0 }: Props) {
  const reduceMotion = useReducedMotion();
  const status = useConsentManagerStatus();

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
            Cookies
          </Text>
          <Text variant="small" as="span" tone="muted">
            Choose which optional cookies AutoGPT may use.
          </Text>
        </div>

        {status === "unavailable" ? (
          <Text
            variant="small"
            as="span"
            role="status"
            tone="muted"
            className="max-w-64 text-right"
          >
            Your privacy choices couldn&apos;t load. A content blocker may be
            stopping them.
          </Text>
        ) : (
          <Button
            type="button"
            size="small"
            variant="secondary"
            disabled={status !== "ready"}
            onClick={openConsentSettings}
          >
            Your privacy choices
          </Button>
        )}
      </div>
    </motion.section>
  );
}
