import { AnimatePresence, motion } from "framer-motion";
import { Tick02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { duration, ease } from "@/components/styles/motion";
import type { ConfirmationView } from "../../useConfirmation";

interface Props {
  confirmation: ConfirmationView | null;
}

/** A short line that says what just happened: "8 emails sent." The same
 *  words twice are drawn, and said, twice. */
export function Confirmation({ confirmation }: Props) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="pointer-events-none fixed inset-x-0 bottom-6 z-floating flex justify-center px-4"
    >
      <AnimatePresence>
        {confirmation ? (
          <motion.div
            key={confirmation.id}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: duration.base, ease: ease.out }}
            className="inline-flex max-w-full items-center gap-2 rounded-pill bg-surface-inverse px-4 py-2.5 shadow-lg"
          >
            <Icon
              icon={Tick02Icon}
              size={14}
              tone="success-light"
              aria-hidden
            />
            <Text as="span" variant="body" tone="inverse">
              {confirmation.text}
            </Text>
          </motion.div>
        ) : null}
      </AnimatePresence>
    </div>
  );
}
