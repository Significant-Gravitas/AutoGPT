"use client";

import { useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import type { Variants } from "framer-motion";

import { GiveAwayDialogs } from "@/components/contextual/SharedConnections/GiveConnection/GiveAwayDialogs";
import { useGiveAway } from "@/components/contextual/SharedConnections/GiveConnection/useGiveAway";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { cn } from "@/lib/utils";
import type { Org } from "@/services/org-team/store";

import { DeleteConfirmDialog } from "../DeleteConfirmDialog/DeleteConfirmDialog";
import { IntegrationsListEmpty } from "../IntegrationsListEmpty/IntegrationsListEmpty";
import { IntegrationsSearch } from "../IntegrationsSearch/IntegrationsSearch";
import { IntegrationsSelectionBar } from "../IntegrationsSelectionBar/IntegrationsSelectionBar";
import { ProviderGroup } from "../ProviderGroup/ProviderGroup";
import { IntegrationsListSkeleton } from "./IntegrationsListSkeleton";
import { useIntegrationsList } from "./useIntegrationsList";
import { duration, ease } from "@/components/styles/motion";

const LIST_CONTAINER_VARIANTS: Variants = {
  hidden: {},
  show: {
    transition: { staggerChildren: 0.08, delayChildren: 0.05 },
  },
};

const LIST_ITEM_VARIANTS: Variants = {
  hidden: { opacity: 0, y: 16 },
  show: {
    opacity: 1,
    y: 0,
    transition: { duration: duration.slow, ease: ease.emphasized },
  },
};

const REDUCED_MOTION_ITEM_VARIANTS: Variants = {
  hidden: { opacity: 0 },
  show: { opacity: 1 },
};

interface Props {
  query: string;
  onQueryChange: (query: string) => void;
  /** Background for the sticky rows; it must match the surface below. */
  stickyClassName: string;
  /** Where the person's connections can be given to others. */
  company: Org | null;
  /** Why nothing can be given now; null while it can. */
  offReason?: string | null;
}

export function IntegrationsList({
  query,
  onQueryChange: setQuery,
  stickyClassName,
  company,
  offReason = null,
}: Props) {
  const {
    providers,
    isLoading,
    isError,
    error,
    refetch,
    isEmpty,
    selection,
    requestDelete,
    isDeleting,
    isDeletingId,
    buildTargets,
  } = useIntegrationsList(query);
  const reduceMotion = useReducedMotion();
  const giveAway = useGiveAway(company?.id ?? "");
  const [pendingDeleteIds, setPendingDeleteIds] = useState<string[]>([]);
  const [pendingForceIds, setPendingForceIds] = useState<string[]>([]);

  function askDelete(ids: string[]) {
    if (ids.length === 0) return;
    setPendingDeleteIds(ids);
  }

  async function confirmDelete() {
    const ids = pendingDeleteIds;
    setPendingDeleteIds([]);
    const { needsConfirmationIds } = await requestDelete(ids);
    if (needsConfirmationIds.length > 0) {
      setPendingForceIds(needsConfirmationIds);
    }
  }

  async function confirmForceDelete() {
    const ids = pendingForceIds;
    setPendingForceIds([]);
    await requestDelete(ids, true);
  }

  const pendingTargets = buildTargets(pendingDeleteIds);
  const pendingNames = pendingTargets.map((t) => t.name ?? t.provider);
  const pendingForceNames = buildTargets(pendingForceIds).map(
    (t) => t.name ?? t.provider,
  );
  // The generic warning talks about agents losing access, which is not what
  // removing a ChatGPT connection does: it stops new ChatGPT-backed chats and
  // leaves everything already said in them alone.
  const pendingNotice = pendingTargets.some((t) => t.provider === "codex")
    ? "New chats can no longer run on your ChatGPT plan — they fall back to the connection AutoGPT picks. Your chat history is kept, and your other integrations are unaffected."
    : undefined;

  if (isLoading) {
    return (
      <div className="flex w-full flex-col gap-3">
        <IntegrationsSearch value={query} onChange={setQuery} disabled />
        <IntegrationsListSkeleton />
      </div>
    );
  }

  if (isError) {
    return (
      <div className="flex w-full flex-col gap-3">
        <IntegrationsSearch value={query} onChange={setQuery} disabled />
        <ErrorCard
          context="integrations"
          responseError={
            error instanceof Error ? { message: error.message } : undefined
          }
          onRetry={() => refetch()}
        />
      </div>
    );
  }

  return (
    <div className="flex w-full flex-col gap-3">
      <div
        className={cn(
          "sticky top-0 z-raised -mx-1 px-1 pt-1 pb-1",
          stickyClassName,
        )}
      >
        <IntegrationsSearch value={query} onChange={setQuery} />
      </div>

      <AnimatePresence initial={false}>
        {selection.selectedCount > 0 && (
          <motion.div
            key="integrations-selection-bar"
            initial={
              reduceMotion
                ? { opacity: 0 }
                : { opacity: 0, height: 0, marginBottom: -12 }
            }
            animate={
              reduceMotion
                ? { opacity: 1 }
                : { opacity: 1, height: "auto", marginBottom: 0 }
            }
            exit={
              reduceMotion
                ? { opacity: 0 }
                : { opacity: 0, height: 0, marginBottom: -12 }
            }
            transition={{ duration: duration.base, ease: ease.out }}
            className={cn(
              "sticky top-2 z-sticky overflow-hidden sm:top-0",
              stickyClassName,
            )}
          >
            <IntegrationsSelectionBar
              selectedCount={selection.selectedCount}
              allSelected={selection.allSelected}
              onSelectAll={selection.selectAll}
              onDeselectAll={selection.clear}
              onDeleteSelected={() => askDelete(selection.selectedIds)}
              isDeleting={isDeleting}
            />
          </motion.div>
        )}
      </AnimatePresence>

      {isEmpty ? (
        <IntegrationsListEmpty query={query} />
      ) : (
        <motion.div
          className="flex flex-col gap-3 pb-4"
          initial={reduceMotion ? false : "hidden"}
          animate={reduceMotion ? undefined : "show"}
          variants={reduceMotion ? undefined : LIST_CONTAINER_VARIANTS}
        >
          {providers.map((provider) => (
            <motion.div
              key={provider.id}
              variants={
                reduceMotion ? REDUCED_MOTION_ITEM_VARIANTS : LIST_ITEM_VARIANTS
              }
            >
              <ProviderGroup
                provider={provider}
                isSelected={selection.isSelected}
                onToggleSelected={selection.toggle}
                onDelete={(id) => askDelete([id])}
                isDeletingId={isDeletingId}
                giving={company ? { ...giveAway.giving, offReason } : undefined}
              />
            </motion.div>
          ))}
        </motion.div>
      )}

      {company ? (
        <GiveAwayDialogs orgID={company.id} giveAway={giveAway} />
      ) : null}

      <DeleteConfirmDialog
        open={pendingDeleteIds.length > 0}
        onOpenChange={(open) => {
          if (!open) setPendingDeleteIds([]);
        }}
        itemNames={pendingNames}
        notice={pendingNotice}
        isPending={isDeleting}
        onConfirm={confirmDelete}
      />

      <DeleteConfirmDialog
        variant="force"
        open={pendingForceIds.length > 0}
        onOpenChange={(open) => {
          if (!open) setPendingForceIds([]);
        }}
        itemNames={pendingForceNames}
        isPending={isDeleting}
        onConfirm={confirmForceDelete}
      />
    </div>
  );
}
