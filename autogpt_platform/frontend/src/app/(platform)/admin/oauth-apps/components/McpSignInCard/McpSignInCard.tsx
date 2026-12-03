"use client";

import { useGetV2CheckMcpSignIn } from "@/app/api/__generated__/endpoints/admin/admin";
import type { APIKeyPermission } from "@/app/api/__generated__/models/aPIKeyPermission";
import type { MCPSignInCheck } from "@/app/api/__generated__/models/mCPSignInCheck";
import { okData } from "@/app/api/helpers";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { toHttpError } from "../../helpers";
import { CheckList } from "../CheckList";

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
        <ReadyBody check={check} />
      ) : (
        <BlockedBody check={check} onRegister={onRegister} />
      )}
    </section>
  );
}

function ReadyBody({ check }: { check: MCPSignInCheck }) {
  return (
    <div className="flex flex-col gap-3">
      <CheckList
        title="MCP clients can sign in to this deployment with OAuth, through:"
        items={appNames(check)}
      />
      <Text variant="small" tone="secondary">
        Give the client that app&apos;s client ID, and its secret if it has one.
        The address the client listens on for its sign-in has to be one of the
        app&apos;s redirect URIs.
      </Text>
    </div>
  );
}

interface BlockedProps {
  check: MCPSignInCheck;
  onRegister: (scopes: APIKeyPermission[]) => void;
}

function BlockedBody({ check, onRegister }: BlockedProps) {
  const apps = appNames(check);
  const notes = check.notes ?? [];

  return (
    <div className="flex flex-col gap-3">
      <CheckList
        title="MCP clients can't sign in to this deployment with OAuth because:"
        items={check.problems ?? []}
      />
      <Text variant="body" tone="body">
        They can still connect with an API key.
      </Text>
      {notes.length > 0 ? (
        <CheckList
          title="The nearest app, and what stops it:"
          items={notes}
          tone="secondary"
        />
      ) : null}
      {apps.length > 0 ? (
        <CheckList
          title="Apps that are ready for them:"
          items={apps}
          tone="secondary"
        />
      ) : (
        <NeededApp scopes={check.scopes} onRegister={onRegister} />
      )}
    </div>
  );
}

interface NeededAppProps {
  scopes: APIKeyPermission[];
  onRegister: (scopes: APIKeyPermission[]) => void;
}

function NeededApp({ scopes, onRegister }: NeededAppProps) {
  return (
    <div className="flex flex-col items-start gap-2">
      <Text variant="body" weight="medium" tone="body">
        An app for MCP clients has to be allowed all of these permissions:
      </Text>
      <ul
        aria-label="Permissions MCP clients ask for"
        className="flex flex-wrap gap-1"
      >
        {scopes.map((scope) => (
          <li key={scope}>
            <Badge variant="outline" size="tiny-normal">
              <span className="font-mono">{scope}</span>
            </Badge>
          </li>
        ))}
      </ul>
      <Button variant="primary" size="small" onClick={() => onRegister(scopes)}>
        Register an app for MCP clients
      </Button>
    </div>
  );
}

function appNames(check: MCPSignInCheck) {
  return (check.apps ?? []).map((app) => `${app.name} (${app.client_id})`);
}
