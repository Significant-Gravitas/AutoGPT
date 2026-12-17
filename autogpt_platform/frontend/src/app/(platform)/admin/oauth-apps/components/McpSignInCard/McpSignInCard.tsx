"use client";

import { useGetV2CheckMcpSignIn } from "@/app/api/__generated__/endpoints/admin/admin";
import type { APIKeyPermission } from "@/app/api/__generated__/models/aPIKeyPermission";
import type { MCPSignInCheck } from "@/app/api/__generated__/models/mCPSignInCheck";
import { okData } from "@/app/api/helpers";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { toHttpError } from "../../helpers";
import { CheckList } from "../CheckList";
import { NeededApp } from "./components/NeededApp";

interface Props {
  onRegister: (scopes: APIKeyPermission[]) => void;
}

export function McpSignInCard({ onRegister }: Props) {
  const {
    data: check,
    isLoading,
    error,
    refetch,
  } = useGetV2CheckMcpSignIn({ query: { select: okData } });

  if (isLoading) {
    return (
      <Skeleton
        data-testid="mcp-sign-in-card-loading"
        className="h-36 w-full rounded-xl"
      />
    );
  }

  if (error || !check) {
    return (
      <ErrorCard
        context="the MCP sign-in check"
        httpError={toHttpError(error)}
        onRetry={() => refetch()}
      />
    );
  }

  const canSignIn = (check.problems ?? []).length === 0;

  return (
    <section
      aria-labelledby="mcp-sign-in-card-title"
      className="flex flex-col gap-3 rounded-xl border border-border-base bg-surface p-4 shadow-sm sm:p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-col gap-0.5">
          <Text id="mcp-sign-in-card-title" variant="large" weight="semibold">
            MCP sign-in
          </Text>
          <Text variant="small" tone="secondary">
            MCP clients connect to{" "}
            <Text as="span" variant="small" mono className="break-all">
              {check.server_url}
            </Text>
          </Text>
        </div>
        <Badge variant={canSignIn ? "success" : "error"}>
          {canSignIn ? "Ready" : "Can't sign in"}
        </Badge>
      </div>
      {canSignIn ? (
        <ReadyBody check={check} onRegister={onRegister} />
      ) : (
        <BlockedBody check={check} onRegister={onRegister} />
      )}
    </section>
  );
}

interface BodyProps {
  check: MCPSignInCheck;
  onRegister: (scopes: APIKeyPermission[]) => void;
}

function ReadyBody({ check, onRegister }: BodyProps) {
  const apps = appNames(check);

  return (
    <div className="flex flex-col gap-3">
      {apps.length > 0 ? (
        <>
          <CheckList
            title="MCP clients can sign in to this deployment with OAuth, through:"
            items={apps}
          />
          <Text variant="small" tone="secondary">
            Give the client that app&apos;s client ID, and its secret if it has
            one. The address the client listens on for its sign-in has to be one
            of the app&apos;s redirect URIs.
          </Text>
        </>
      ) : null}
      {check.self_registration ? (
        <Text variant="body" tone="body">
          MCP clients can register themselves to sign in, so they need no client
          ID (OAUTH_DYNAMIC_CLIENT_REGISTRATION is on).
        </Text>
      ) : null}
      {check.metadata_documents ? (
        <Text variant="body" tone="body">
          Claude, ChatGPT and Claude Code sign in with a metadata document, so
          they need no client ID (OAUTH_CLIENT_ID_METADATA_DOCUMENTS is on).
        </Text>
      ) : null}
      {apps.length === 0 ? (
        <NeededApp check={check} onRegister={onRegister} />
      ) : null}
    </div>
  );
}

function BlockedBody({ check, onRegister }: BodyProps) {
  const apps = appNames(check);

  return (
    <div className="flex flex-col gap-3">
      <CheckList
        title="MCP clients can't sign in to this deployment with OAuth because:"
        items={check.problems ?? []}
      />
      <Text variant="body" tone="body">
        They can still connect with an API key.
      </Text>
      {apps.length > 0 ? (
        <CheckList
          title="Apps that are ready for them:"
          items={apps}
          tone="secondary"
        />
      ) : (
        <NeededApp check={check} onRegister={onRegister} />
      )}
    </div>
  );
}

function appNames(check: MCPSignInCheck) {
  return (check.apps ?? []).map((app) => `${app.name} (${app.client_id})`);
}
