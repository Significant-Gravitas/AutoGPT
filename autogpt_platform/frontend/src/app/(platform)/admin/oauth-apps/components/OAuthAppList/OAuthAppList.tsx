"use client";

import type { AdminOAuthApp } from "@/app/api/__generated__/models/adminOAuthApp";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { PaginationControls } from "@/components/molecules/PaginationControls/PaginationControls";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";

import { toHttpError } from "../../helpers";
import { OAuthAppListSkeleton } from "./components/OAuthAppListSkeleton";
import { OAuthAppRow } from "./components/OAuthAppRow/OAuthAppRow";
import { useOAuthAppList } from "./useOAuthAppList";

interface Props {
  onEdit: (app: AdminOAuthApp) => void;
  onDelete: (app: AdminOAuthApp) => void;
}

export function OAuthAppList({ onEdit, onDelete }: Props) {
  const list = useOAuthAppList();

  return (
    <section
      aria-labelledby="oauth-app-list-title"
      className="flex flex-col gap-3"
    >
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <Text id="oauth-app-list-title" variant="h4" as="h2">
          Registered apps
        </Text>
        <SearchInput
          size="small"
          className="sm:max-w-xs"
          value={list.searchText}
          onChange={list.setSearchText}
          placeholder="Search name, client ID or description"
          aria-label="Search apps"
          maxLength={200}
          loading={list.isSearching}
        />
      </div>
      <ListBody list={list} onEdit={onEdit} onDelete={onDelete} />
      {list.totalPages > 1 ? (
        <PaginationControls
          currentPage={list.page}
          totalPages={list.totalPages}
          onPageChange={list.goToPage}
        />
      ) : null}
    </section>
  );
}

interface BodyProps extends Props {
  list: ReturnType<typeof useOAuthAppList>;
}

function ListBody({ list, onEdit, onDelete }: BodyProps) {
  if (list.isLoading) return <OAuthAppListSkeleton />;

  if (list.error) {
    return (
      <ErrorCard
        context="OAuth apps"
        httpError={toHttpError(list.error)}
        onRetry={() => list.retry()}
      />
    );
  }

  if (list.isEmpty) {
    return (
      <div className="rounded-xl border border-dashed border-border-base p-8 text-center">
        <Text variant="body" tone="secondary">
          {list.search
            ? `No apps match “${list.search}”.`
            : "No OAuth apps are registered yet."}
        </Text>
      </div>
    );
  }

  return (
    <ul aria-label="OAuth apps" className="flex flex-col gap-3">
      {list.apps.map((app) => (
        <OAuthAppRow
          key={app.id}
          app={app}
          onEdit={onEdit}
          onDelete={onDelete}
        />
      ))}
    </ul>
  );
}
