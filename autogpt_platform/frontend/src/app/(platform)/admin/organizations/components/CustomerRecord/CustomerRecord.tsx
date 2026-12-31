"use client";

import { useGetAdminGetATeamOrganizationSPlan } from "@/app/api/__generated__/endpoints/admin/admin";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { okData } from "@/app/api/helpers";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { useOrganizationSwitch } from "../TurnOffDialog/useOrganizationSwitch";
import { CustomerMark } from "../CustomerMark";
import { CustomerPanel } from "../CustomerPanel";
import { CustomerActions } from "./components/CustomerActions";
import {
  CustomerDialogs,
  type CustomerJob,
} from "./components/CustomerDialogs";
import { describeNotInEffect, getFacts } from "./helpers";

interface Props {
  orgID: string;
  /** Known from a list or a receipt before the rest has loaded. */
  name: string;
  /** Undefined while they load, or when they don't. */
  setups: PendingCustomerSetup[] | undefined;
  /** A dialog to open with it. */
  initialJob?: CustomerJob;
  /** The invoice of a setup that was given just now. */
  invoice?: string;
  onSetUp: (email: string) => void;
  onClose: () => void;
}

/** An organization with what it bought, and what staff can do about it. */
export function CustomerRecord({
  orgID,
  name,
  setups,
  initialJob,
  invoice,
  onSetUp,
  onClose,
}: Props) {
  const [job, setJob] = useState<CustomerJob | null>(initialJob ?? null);
  const query = useGetAdminGetATeamOrganizationSPlan(orgID, {
    query: { select: okData, staleTime: 0, retry: 1 },
  });
  const org = query.data;
  const toggle = useOrganizationSwitch({
    org_id: orgID,
    name: org?.name ?? name,
  });
  // What is here may be from before a save, until a read works again.
  const isOld = !!org && (query.isError || query.failureCount > 0);
  const notInEffect = org ? describeNotInEffect(org) : null;

  function openJob(next: CustomerJob) {
    // They went on after all, and what opens may turn them off again.
    if (org?.access_enabled) toggle.forgetError();
    setJob(next);
  }

  return (
    <>
      <CustomerPanel
        title={org?.name ?? name}
        mark={<CustomerMark name={org?.name ?? name} />}
        badge={
          org && !isOld ? (
            <Badge variant={notInEffect ? "warning" : "success"} size="small">
              {notInEffect ? "Not in effect" : "In effect"}
            </Badge>
          ) : null
        }
        subtitle={
          org?.owner_email ? (
            <Text variant="small" tone="muted" className="break-all">
              {`Owner: ${org.owner_email}`}
            </Text>
          ) : null
        }
        onClose={onClose}
      >
        {org ? (
          <>
            {isOld ? (
              <NotLoaded
                retryLabel="Try again"
                onRetry={() => void query.refetch()}
                isLoading={query.isFetching}
              >
                {"We couldn't refresh this customer."}
              </NotLoaded>
            ) : null}
            {notInEffect && !isOld ? (
              <Text variant="body" tone="secondary" className="break-words">
                {notInEffect}
              </Text>
            ) : null}
            {org.access_enabled || isOld ? null : (
              <Text variant="body" tone="secondary" className="break-words">
                {`Organizations are off for ${org.name}.`}
              </Text>
            )}
            <dl className="grid grid-cols-2 gap-x-6 gap-y-3">
              {getFacts(org).map(({ label, value, isWarning }) => (
                <div key={label} className="flex min-w-0 flex-col gap-0.5">
                  <Text variant="small" as="dt" tone="muted">
                    {label}
                  </Text>
                  <Text
                    variant="body"
                    as="dd"
                    weight="medium"
                    tone={isWarning ? "warning-strong" : undefined}
                    className="break-words"
                  >
                    {value}
                  </Text>
                </div>
              ))}
              {org.plan?.note ? (
                <div className="col-span-2 flex min-w-0 flex-col gap-0.5">
                  <Text variant="small" as="dt" tone="muted">
                    Note
                  </Text>
                  <Text variant="body" as="dd" className="break-words">
                    {org.plan.note}
                  </Text>
                </div>
              ) : null}
            </dl>
            {isOld ? null : (
              <CustomerActions
                org={org}
                isTurning={toggle.isSending}
                onTurnOn={() => toggle.turn(true)}
                onJob={openJob}
                onSetUp={onSetUp}
              />
            )}
            {toggle.error && (isOld || !org.access_enabled) ? (
              <Text variant="small" tone="error" className="break-words">
                {toggle.error}
              </Text>
            ) : null}
          </>
        ) : query.isError ? (
          <NotLoaded retryLabel="Retry" onRetry={() => void query.refetch()}>
            {"Couldn't load this customer."}
          </NotLoaded>
        ) : (
          <div aria-busy="true" className="grid grid-cols-2 gap-x-6 gap-y-3">
            {[0, 1, 2, 3].map((fact) => (
              <Skeleton key={fact} className="h-10 w-full rounded-lg" />
            ))}
          </div>
        )}
      </CustomerPanel>
      {org && job ? (
        <CustomerDialogs
          org={org}
          job={job}
          setups={setups}
          invoice={invoice}
          onJob={setJob}
          onClose={() => setJob(null)}
        />
      ) : null}
    </>
  );
}

interface NotLoadedProps {
  children: string;
  retryLabel: string;
  isLoading?: boolean;
  onRetry: () => void;
}

function NotLoaded({
  children,
  retryLabel,
  isLoading,
  onRetry,
}: NotLoadedProps) {
  return (
    <div role="status" className="flex items-center justify-between gap-3">
      <Text variant="body" tone="secondary">
        {children}
      </Text>
      <Button
        variant="secondary"
        size="small"
        loading={isLoading}
        onClick={onRetry}
        className="shrink-0"
      >
        {retryLabel}
      </Button>
    </div>
  );
}
