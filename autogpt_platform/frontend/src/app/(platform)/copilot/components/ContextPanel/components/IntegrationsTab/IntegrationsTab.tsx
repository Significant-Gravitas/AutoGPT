"use client";

import Link from "next/link";
import {
  ArrowRight01Icon,
  Delete02Icon,
  Loading03Icon,
  PlusSignIcon,
  Share01Icon,
} from "@hugeicons/core-free-icons";
import type { ExpertCredentialRef } from "@/app/api/__generated__/models/expertCredentialRef";
import { ExpertConnectServiceDialog } from "@/app/(platform)/team/[expertId]/components/ExpertIntegrationsSection/ExpertConnectServiceDialog";
import {
  groupExpertIntegrations,
  TYPE_LABELS,
} from "@/app/(platform)/team/[expertId]/components/ExpertIntegrationsSection/ExpertIntegrationGroups";
import { UseExistingCredentialsDialog } from "@/app/(platform)/team/[expertId]/components/ExpertIntegrationsSection/UseExistingCredentialsDialog";
import { useExpertIntegrationsSection } from "@/app/(platform)/team/[expertId]/components/ExpertIntegrationsSection/useExpertIntegrationsSection";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { formatCredentialName } from "@/components/contextual/IntegrationsPanel/helpers";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";
import { cn } from "@/lib/utils";
import { useCopilotUIStore, type ContextPanelExpert } from "../../../../store";
import { StackSection } from "../../../WorkspaceFileCards/components/StackSection";
import { PanelEmptyState } from "../PanelEmptyState/PanelEmptyState";
import { ToolsArt } from "../PanelEmptyState/ToolsArt";

/** The chat's expert's integrations, laid out like the files tab: a titled
 *  card of rows, or an empty state that offers the first connection. Same
 *  add / use existing / remove actions as the expert's page. */
interface Props {
  /** Render nothing until the expert has an integration: for a digest such
   *  as the profile, where an empty state would only take room. */
  hideWhenEmpty?: boolean;
}

export function IntegrationsTab({ hideWhenEmpty = false }: Props) {
  const expert = useCopilotUIStore((s) => s.contextPanelExpert);
  if (!expert) return null;

  return (
    <IntegrationsTabContent expert={expert} hideWhenEmpty={hideWhenEmpty} />
  );
}

interface ContentProps {
  expert: ContextPanelExpert;
  hideWhenEmpty: boolean;
}

function IntegrationsTabContent({ expert, hideWhenEmpty }: ContentProps) {
  const {
    granted,
    grantable,
    isConnecting,
    isUsingExisting,
    openUseExisting,
    closeUseExisting,
    openConnect,
    closeConnect,
    connectCredential,
    grantExistingCredential,
    removeIntegration,
    isGranting,
    isRevoking,
    isLoading,
    isError,
    isGrantableError,
    refetch,
  } = useExpertIntegrationsSection(expert.id);
  const groups = groupExpertIntegrations(granted);
  const canUseExisting = grantable.length > 0 && !isError && !isGrantableError;

  if (hideWhenEmpty && (isLoading || isError || groups.length === 0)) {
    return null;
  }

  return (
    <div className="flex flex-col gap-6">
      {isGrantableError && !isError ? (
        <div className="flex items-center justify-between gap-3 rounded-xl bg-warning-surface px-3 py-2 ring-1 ring-warning-border ring-inset">
          <Text tone="warning" variant="small">
            Couldn&apos;t load your connected services, so &ldquo;Use
            existing&rdquo; is unavailable.
          </Text>
          <Button
            variant="secondary"
            size="small"
            onClick={() => void refetch()}
          >
            Retry
          </Button>
        </div>
      ) : null}
      {isLoading ? (
        <Skeleton className="h-24 w-full rounded-lg" />
      ) : isError ? (
        <ErrorCard
          context="this expert's integrations"
          hint="We could not load what this expert can reach."
          onRetry={refetch}
        />
      ) : groups.length === 0 ? (
        <PanelEmptyState
          art={<ToolsArt />}
          title="No integrations yet"
          description={`Connect a tool and ${expert.name} can use it on your behalf.`}
          footer={<ExpertPageLink expert={expert} className="justify-center" />}
        >
          <Button
            variant="primary"
            size="small"
            leadingIcon={PlusSignIcon}
            onClick={openConnect}
          >
            Add integration
          </Button>
          {canUseExisting && (
            <Button
              variant="secondary"
              size="small"
              leadingIcon={Share01Icon}
              onClick={openUseExisting}
            >
              Use existing
            </Button>
          )}
        </PanelEmptyState>
      ) : (
        <StackSection
          title={`${expert.name}'s integrations`}
          count={granted.length}
          action={
            <>
              {canUseExisting && (
                <Button
                  variant="ghost"
                  tone="quiet-subtle"
                  size="icon-2xs"
                  shape="soft"
                  withTooltip={false}
                  onClick={openUseExisting}
                  aria-label="Use existing"
                >
                  <Icon icon={Share01Icon} size={14} />
                </Button>
              )}
              <Button
                variant="ghost"
                tone="quiet-subtle"
                size="icon-2xs"
                shape="soft"
                withTooltip={false}
                onClick={openConnect}
                aria-label="Add integration"
              >
                <Icon icon={PlusSignIcon} size={14} />
              </Button>
            </>
          }
        >
          <div className="grid">
            {groups.flatMap((group) =>
              group.integrations.map((integration) => (
                <IntegrationRow
                  key={integration.credential_id}
                  serviceName={group.name}
                  icon={group.icon}
                  integration={integration}
                  isRemoving={isRevoking}
                  onRemove={() => removeIntegration(integration.credential_id)}
                />
              )),
            )}
          </div>
          <div className="px-2.5">
            <ExpertPageLink expert={expert} className="justify-between py-2" />
          </div>
        </StackSection>
      )}

      <UseExistingCredentialsDialog
        open={isUsingExisting}
        expertName={expert.name}
        credentials={grantable}
        isGranting={isGranting}
        onUse={(credentialId) => {
          grantExistingCredential(credentialId);
          closeUseExisting();
        }}
        onClose={closeUseExisting}
      />
      <ExpertConnectServiceDialog
        open={isConnecting}
        expertName={expert.name}
        onClose={closeConnect}
        onConnected={(credential) => {
          connectCredential(credential);
          closeConnect();
        }}
      />
    </div>
  );
}

interface ExpertPageLinkProps {
  expert: ContextPanelExpert;
  className?: string;
}

function ExpertPageLink({ expert, className }: ExpertPageLinkProps) {
  return (
    <Link
      href={`/team/${expert.id}`}
      className={cn(
        "flex items-center gap-1 text-body-sm leading-inherit font-medium text-foreground-body transition-colors hover:text-foreground-base",
        className,
      )}
    >
      Open {expert.name}&apos;s page
      <Icon icon={ArrowRight01Icon} size={14} aria-hidden />
    </Link>
  );
}

interface RowProps {
  serviceName: string;
  icon: string;
  integration: ExpertCredentialRef;
  isRemoving: boolean;
  onRemove: () => void;
}

/** A files-tab style row: logo tile, service and account, and a remove action
 *  that fades in on hover (always shown where there is no hover). */
function IntegrationRow({
  serviceName,
  icon,
  integration,
  isRemoving,
  onRemove,
}: RowProps) {
  const name = formatCredentialName(integration.title, integration.provider);

  return (
    <div
      className="group flex items-center gap-3 rounded-lg px-2.5 py-2 transition-colors hover:bg-surface-hover/70"
      data-testid="expert-integration-row"
    >
      <span className="flex size-10 shrink-0 items-center justify-center rounded-xl border border-border-base bg-surface">
        <IntegrationLogo
          provider={icon}
          alt={`${serviceName} logo`}
          size={20}
        />
      </span>
      <span className="flex min-w-0 flex-1 flex-col">
        <Text
          tone="primary"
          variant="body"
          weight="medium"
          as="span"
          className="truncate"
        >
          {serviceName}
        </Text>
        <Text tone="muted" variant="small" as="span" className="truncate">
          {name} · {TYPE_LABELS[integration.type] ?? integration.type}
        </Text>
      </span>
      <span
        aria-hidden
        title="Ready"
        className="size-1.5 shrink-0 rounded-full bg-success"
      />
      <span className="flex shrink-0 opacity-0 transition-opacity group-hover:opacity-100 has-[:focus-visible]:opacity-100 [@media(hover:none)]:opacity-100">
        <Button
          variant="ghost"
          tone="quiet-danger"
          size="icon-xs"
          shape="soft"
          withTooltip={false}
          onClick={onRemove}
          disabled={isRemoving}
          aria-busy={isRemoving}
          aria-label={`Remove ${name}`}
        >
          <Icon
            icon={isRemoving ? Loading03Icon : Delete02Icon}
            size={14}
            spin={isRemoving}
          />
        </Button>
      </span>
    </div>
  );
}
