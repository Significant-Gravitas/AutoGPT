"use client";

import {
  AnimatePresence,
  MotionConfig,
  motion,
  useReducedMotion,
} from "framer-motion";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { ListLoading, ListView } from "./components/ListView";
import { DetailView } from "./components/DetailView/DetailView";
import {
  ConnectOwnerProvider,
  ownerInSentence,
  type AskWhose,
  type ConnectOwner,
} from "./owner/ConnectOwner";
import { OfferToGive } from "./owner/OfferToGive";
import { useConnectServiceDialog } from "./useConnectServiceDialog";
import { useMeasuredHeight } from "./useMeasuredHeight";
import { duration, ease } from "@/components/styles/motion";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title?: React.ReactNode;
  description?: string;
  onConnected?: (credential: CredentialsMetaResponse) => void;
  initialProviderId?: string | null;
  /** Opens with the service search already filled in. */
  initialQuery?: string;
  preferMcp?: boolean;
  /** Asks whose the connection will be. Without it, it is the person's own. */
  askWhose?: AskWhose;
  /** After it was given to a team or the organization, in place of the
   *  dialog's own words. */
  onGiven?: (credential: CredentialsMetaResponse, owner: ConnectOwner) => void;
}

const DEFAULT_TITLE = "Connect a service";
const DEFAULT_DESCRIPTION =
  "Choose a service to connect your account or view its setup instructions.";

function describeFor(owner: ConnectOwner | null | undefined) {
  if (!owner || owner.kind === "you") return DEFAULT_DESCRIPTION;
  return `Choose a service to connect for ${ownerInSentence(owner, "this")}.`;
}

const TRANSITION = { duration: duration.fast, ease: ease.out };
const HEIGHT_TRANSITION = {
  duration: duration.base,
  ease: ease.out,
};

const stepVariants = {
  initial: (direction: number) => ({ x: 16 * direction, opacity: 0 }),
  active: { x: 0, opacity: 1 },
  exit: (direction: number) => ({ x: -16 * direction, opacity: 0 }),
};

const reducedVariants = {
  initial: { opacity: 0 },
  active: { opacity: 1 },
  exit: { opacity: 0 },
};

export function ConnectServiceDialog({
  open,
  onOpenChange,
  title = DEFAULT_TITLE,
  description,
  onConnected,
  initialProviderId,
  initialQuery,
  preferMcp,
  askWhose,
  onGiven,
}: Props) {
  const {
    query,
    setQuery,
    providers,
    popular,
    isLoading,
    isError,
    error,
    refetch,
    view,
    direction,
    selectedProvider,
    handleSelect,
    handleBack,
    handleSuccess,
    owner,
    setOwner,
    running,
    setRunning,
    ownListRead,
    offer,
    handleSignInInstead,
  } = useConnectServiceDialog({
    open,
    onOpenChange,
    onConnected,
    initialProviderId,
    initialQuery,
    askWhose,
    onGiven,
  });

  const reduceMotion = useReducedMotion();
  const variants = reduceMotion ? reducedVariants : stepVariants;
  const [contentRef, contentHeight] = useMeasuredHeight<HTMLDivElement>();

  const detail = selectedProvider ? (
    <DetailView
      provider={selectedProvider}
      onBack={handleBack}
      onSuccess={handleSuccess}
      preferMcp={preferMcp}
    />
  ) : null;

  return (
    <>
      <Dialog
        title={title}
        styling={{ maxWidth: "40rem" }}
        controlled={{
          isOpen: open,
          set: (next) => onOpenChange(next),
        }}
      >
        <Dialog.Content>
          <MotionConfig transition={TRANSITION}>
            <motion.div
              className="relative overflow-hidden px-2"
              animate={{ height: contentHeight ?? "auto" }}
              transition={reduceMotion ? { duration: 0 } : HEIGHT_TRANSITION}
            >
              <div ref={contentRef}>
                <AnimatePresence mode="wait" initial={false} custom={direction}>
                  {view === "list" ? (
                    <motion.div
                      key="list"
                      custom={direction}
                      variants={variants}
                      initial="initial"
                      animate="active"
                      exit="exit"
                    >
                      {isLoading ? (
                        <ListLoading />
                      ) : isError ? (
                        <ErrorCard
                          context="providers"
                          responseError={
                            error instanceof Error
                              ? { message: error.message }
                              : undefined
                          }
                          onRetry={() => refetch()}
                        />
                      ) : (
                        <ListView
                          query={query}
                          setQuery={setQuery}
                          providers={providers}
                          popular={popular}
                          onSelect={handleSelect}
                          description={
                            description ?? describeFor(askWhose?.preset)
                          }
                          orgID={askWhose?.orgID}
                        />
                      )}
                    </motion.div>
                  ) : (
                    <motion.div
                      key={`detail-${selectedProvider?.id}`}
                      custom={direction}
                      variants={variants}
                      initial="initial"
                      animate="active"
                      exit="exit"
                    >
                      {askWhose ? (
                        <ConnectOwnerProvider
                          orgID={askWhose.orgID}
                          owner={owner}
                          setOwner={setOwner}
                          isAskedFirst={askWhose.preset === null}
                          isForOthers={askWhose.isForOthers ?? false}
                          running={running}
                          setRunning={setRunning}
                          ownListRead={ownListRead}
                        >
                          {detail}
                        </ConnectOwnerProvider>
                      ) : (
                        detail
                      )}
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </motion.div>
          </MotionConfig>
        </Dialog.Content>
      </Dialog>
      <OfferToGive offer={offer} onSignInInstead={handleSignInInstead} />
    </>
  );
}
