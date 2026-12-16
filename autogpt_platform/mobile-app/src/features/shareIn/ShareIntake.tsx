import { useShareIntentContext, type ShareIntent } from "expo-share-intent";
import { useLayoutEffect, useRef, useState } from "react";

import { IncomingShareSheet } from "./components/IncomingShareSheet/IncomingShareSheet";
import type { SendResult } from "./components/IncomingShareSheet/useIncomingShareSheet";
import { sharedContent, type SharedContent } from "./helpers";
import { discardSharedCopies, shareCopyFolders } from "./sharedCopies";

interface Delivery {
  key: number;
  content: SharedContent;
}

/** Opens the share sheet over the app when another app has shared something. */
export function ShareIntake() {
  const { hasShareIntent, shareIntent, resetShareIntent } = useShareIntentContext();
  const intent = hasShareIntent ? shareIntent : null;
  const [tracked, setTracked] = useState(() => ({ intent, delivery: makeDelivery(intent, 0) }));
  if (tracked.intent !== intent) {
    setTracked({ intent, delivery: makeDelivery(intent, tracked.delivery.key + 1) });
  }
  const delivery = intent ? tracked.delivery : null;
  const current = useRef<Delivery | null>(null);
  const inFlight = useRef(new WeakMap<Delivery, Promise<SendResult>>());
  const [interruptedDelivery, setInterruptedDelivery] = useState<number | null>(null);
  useLayoutEffect(() => {
    const previous = current.current;
    current.current = delivery;
    if (previous && delivery && previous !== delivery) {
      const retained = new Set(delivery.content.files.map((file) => file.uri));
      const copies = previous.content.files.filter((file) => !retained.has(file.uri));
      const sending = inFlight.current.get(previous);
      if (sending) {
        void sending.then((result) => {
          discardSharedCopies(copies);
          if (result === "interrupted" && current.current === delivery) {
            setInterruptedDelivery(delivery.key);
          }
        });
      } else {
        discardSharedCopies(copies);
      }
    }
  }, [delivery]);

  if (!delivery) return null;
  return (
    <IncomingShareSheet
      key={delivery.key}
      content={delivery.content}
      previousSendInterrupted={interruptedDelivery === delivery.key}
      onSend={(send) => {
        if (current.current === delivery && !inFlight.current.has(delivery)) {
          const sending = send().finally(() => inFlight.current.delete(delivery));
          inFlight.current.set(delivery, sending);
        }
      }}
      onDone={() => {
        if (current.current === delivery) resetShareIntent();
      }}
    />
  );
}

function makeDelivery(intent: ShareIntent | null, key: number): Delivery {
  return {
    key,
    content: intent ? sharedContent(intent, shareCopyFolders()) : { text: null, files: [] },
  };
}
