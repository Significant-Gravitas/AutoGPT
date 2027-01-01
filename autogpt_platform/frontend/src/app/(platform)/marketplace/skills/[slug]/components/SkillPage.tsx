"use client";

import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { formatMarketplaceCount } from "@/app/(platform)/marketplace/formatMarketplaceCount";
import {
  Avatar,
  AvatarFallback,
  AvatarImage,
} from "@/components/atoms/Avatar/Avatar";
import { Icon } from "@/components/atoms/Icon/Icon";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { ConnectServiceDialog } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/ConnectServiceDialog";
import { formatProviderList } from "@/components/contextual/IntegrationsPanel/helpers";
import { SkillFileViewer } from "@/components/contextual/SkillPackage/SkillFileViewer";
import { SkillPackageFileList } from "@/components/contextual/SkillPackage/SkillPackageFileList";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";
import { cn } from "@/lib/utils";
import { ArrowLeft02Icon, BookOpen01Icon } from "@hugeicons/core-free-icons";
import Link from "next/link";
import { notFound } from "next/navigation";
import { getCategoryAccent } from "../../../components/ExpertsSection/helpers";
import { SkillCard } from "../../../components/SkillsSection/components/SkillCard";
import { formatCategoryLabel } from "../../../components/SkillsSection/helpers";
import { ExpertSection } from "../../../experts/[expertId]/components/ExpertSection";
import { ConnectStep } from "./ConnectStep";
import { SkillActions } from "./SkillActions";
import { SkillBody } from "./SkillBody";
import { useSkillPage } from "./useSkillPage";

const MAIN_CLASS =
  "mx-auto flex w-full max-w-[760px] flex-col px-6 pb-24 pt-8 md:px-8";

interface Props {
  slug: string;
}

export function SkillPage({ slug }: Props) {
  const {
    skill,
    isLoggedIn,
    isLoading,
    isError,
    isNotFound,
    refetch,
    isReady,
    isAdded,
    isAdding,
    offReason,
    experts,
    addToAutoPilot,
    addToExpert,
    pendingConnections,
    moreSkills,
    files,
    openFilePath,
    openFile,
    closeFile,
    isConnectOpen,
    openConnect,
    setIsConnectOpen,
    handleConnected,
  } = useSkillPage(slug);

  // A bookmarked URL reaches this page without passing the marketplace shelf,
  // so the shelf being hidden is not what keeps the feature dark.
  if (isNotFound) notFound();

  if (isLoading) return <SkillPageSkeleton />;

  if (isError || !skill) {
    return (
      <main className={MAIN_CLASS}>
        <BackToMarketplaceLink />
        <ErrorCard
          isSuccess={false}
          responseError={{ message: "Couldn't load this skill right now" }}
          context="marketplace skill"
          onRetry={() => refetch()}
          className="max-w-md"
        />
      </main>
    );
  }

  const title = skill.title;
  const { accent, icon } = getCategoryAccent(skill.categories[0]);
  const providers = skill.required_providers;

  return (
    <main className={MAIN_CLASS}>
      <BackToMarketplaceLink />

      <header>
        <div className="flex flex-wrap items-center gap-4 sm:gap-5">
          <span
            className={cn(
              "inline-flex h-18 w-18 shrink-0 items-center justify-center rounded-2xl bg-surface shadow-sm ring-1 ring-foreground-base/5",
              accent.icon,
            )}
          >
            <Icon icon={BookOpen01Icon} size={32} aria-hidden />
          </span>
          <div className="min-w-0 flex-1">
            <h1 className="text-heading leading-8 font-semibold tracking-heading text-foreground-strong">
              {title}
            </h1>
            {icon && skill.categories[0] ? (
              <span
                className={cn(
                  "mt-2 inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-caption font-medium",
                  accent.pill,
                )}
              >
                <Icon icon={icon} size={12} aria-hidden />
                {formatCategoryLabel(skill.categories[0])}
              </span>
            ) : null}
          </div>
          <SkillActions
            slug={slug}
            isLoggedIn={isLoggedIn}
            isReady={isReady}
            isAdded={isAdded}
            isAdding={isAdding}
            offReason={offReason}
            experts={experts}
            onAdd={addToAutoPilot}
            onAddToExpert={addToExpert}
          />
        </div>
        {/* Not where nothing is off: it is installed, there is no expert to
            install it for, and nothing to connect. */}
        {isLoggedIn &&
        isReady &&
        (!isAdded || experts.length > 0 || pendingConnections.length > 0) ? (
          <PlanLine className="mt-4" />
        ) : null}

        <p className="mt-5 max-w-[60ch] text-body-lg leading-7 text-foreground-secondary">
          {skill.description}
        </p>

        <div className="mt-3 flex flex-wrap items-center gap-x-2 gap-y-1 text-body-sm leading-inherit text-foreground-secondary">
          <span className="inline-flex items-center gap-1.5">
            <Avatar className="h-5 w-5">
              {skill.creator_avatar ? (
                <AvatarImage
                  src={skill.creator_avatar}
                  alt={skill.creator ?? "AutoGPT"}
                />
              ) : null}
              <AvatarFallback>{skill.creator ?? "AutoGPT"}</AvatarFallback>
            </Avatar>
            by {skill.creator ?? "AutoGPT"}
          </span>
          <span aria-hidden>·</span>
          <span>
            {skill.install_count === 0
              ? "New"
              : `${formatMarketplaceCount(skill.install_count)} installed`}
          </span>
          {skill.updated_at ? (
            <>
              <span aria-hidden>·</span>
              <span>
                Updated <RelativeTime date={skill.updated_at} variant="short" />
              </span>
            </>
          ) : null}
          {skill.source_repo ? (
            <>
              <span aria-hidden>·</span>
              <span>
                From{" "}
                {skill.source_url ? (
                  <a
                    href={skill.source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="underline decoration-foreground-disabled underline-offset-2 hover:text-foreground-strong"
                  >
                    {skill.source_repo}
                  </a>
                ) : (
                  skill.source_repo
                )}
              </span>
            </>
          ) : null}
          {skill.license ? (
            <>
              <span aria-hidden>·</span>
              <span>License: {skill.license}</span>
            </>
          ) : null}
          {providers.length > 0 ? (
            <>
              <span aria-hidden>·</span>
              <span className="inline-flex items-center gap-1.5">
                Works with
                <IntegrationLogo provider={providers[0]} size={14} alt="" />
                {formatProviderList(providers)}
              </span>
            </>
          ) : null}
        </div>

        {isAdded && pendingConnections.length > 0 ? (
          <ConnectStep
            offReason={offReason}
            providers={pendingConnections}
            onConnect={openConnect}
          />
        ) : null}
      </header>

      <div className="mt-8 flex flex-col gap-10 border-t border-border-base pt-8">
        <ExpertSection
          title="Instructions"
          description={
            skill.body.trim()
              ? "Instructions your experts follow when using this skill."
              : "This skill has no instructions yet."
          }
        >
          {skill.body.trim() ? (
            <SkillBody
              body={skill.body}
              title={title}
              packagePaths={files.map((file) => file.path)}
              onOpenFile={openFile}
            />
          ) : null}
        </ExpertSection>

        {files.length > 0 ? (
          <ExpertSection
            title="Package contents"
            count={files.length}
            description="Files installed alongside these instructions."
          >
            <SkillPackageFileList files={files} onOpenFile={openFile} />
          </ExpertSection>
        ) : null}

        {skill.triggers.length > 0 ? (
          <ExpertSection
            title="Triggers"
            count={skill.triggers.length}
            description="Phrases that help your experts find this skill."
          >
            <div className="flex flex-wrap gap-2">
              {skill.triggers.map((trigger) => (
                <span
                  key={trigger}
                  className="rounded-lg bg-surface-hover px-2.5 py-1 text-body font-medium text-foreground-secondary"
                >
                  {trigger}
                </span>
              ))}
            </div>
          </ExpertSection>
        ) : null}

        {moreSkills.length > 0 ? (
          <ExpertSection title="More skills">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              {moreSkills.map((other) => (
                <SkillCard key={other.slug} skill={other} isInstalled={false} />
              ))}
            </div>
          </ExpertSection>
        ) : null}
      </div>

      <SkillFileViewer
        source={{ kind: "listing", slug }}
        path={openFilePath}
        onClose={closeFile}
      />

      <ConnectServiceDialog
        preferMcp
        open={isConnectOpen}
        onOpenChange={setIsConnectOpen}
        title={`Connect ${formatProviderList(providers)}`}
        description={`${title}'s steps use ${formatProviderList(providers)}.`}
        onConnected={handleConnected}
      />
    </main>
  );
}

function BackToMarketplaceLink() {
  return (
    <Link
      href="/marketplace#skills"
      className="mb-6 inline-flex w-fit items-center gap-1.5 text-body-sm leading-inherit text-foreground-tertiary transition-colors hover:text-foreground-strong"
      data-testid="skill-back-to-marketplace"
    >
      <Icon icon={ArrowLeft02Icon} size={14} aria-hidden />
      Back to marketplace
    </Link>
  );
}

// Matches the loaded page's shape so nothing shifts when the data lands.
function SkillPageSkeleton() {
  return (
    <main className={MAIN_CLASS} role="status" aria-busy="true">
      <Skeleton className="mb-6 h-4 w-40" />
      <div className="flex flex-wrap items-center gap-4 sm:gap-5">
        <Skeleton className="h-18 w-18 shrink-0 rounded-2xl" />
        <div className="min-w-0 flex-1 space-y-2">
          <Skeleton className="h-7 w-2/3" />
          <Skeleton className="h-5 w-24 rounded-md" />
        </div>
        <Skeleton className="h-9 w-28 rounded-pill" />
      </div>
      <Skeleton className="mt-5 h-6 w-4/5" />
      <Skeleton className="mt-3 h-4 w-3/5" />
      <div className="mt-8 space-y-3 border-t border-border-base pt-8">
        <Skeleton className="h-4 w-full" />
        <Skeleton className="h-4 w-full" />
        <Skeleton className="h-4 w-2/3" />
      </div>
    </main>
  );
}
