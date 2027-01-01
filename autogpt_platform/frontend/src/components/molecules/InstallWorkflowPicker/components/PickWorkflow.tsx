import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import type { InstallWorkflowSource } from "../helpers";
import type { WorkflowSearch } from "../useWorkflowSearch";
import { WorkflowTile } from "./WorkflowTile";

export interface WorkflowOption {
  key: string;
  name: string;
  subtitle: string;
  imageUrl?: string | null;
  onInstall: () => void;
}

interface Props {
  search: WorkflowSearch;
  sources: { id: InstallWorkflowSource; label: string }[];
  placeholder: string;
  options: WorkflowOption[];
  emptyLine: string;
  /** Under the list. */
  note?: string;
  /** The option being installed. */
  pendingKey: string | null;
}

/** A search over two sources, with a row for each workflow found. */
export function PickWorkflow({
  search,
  sources,
  placeholder,
  options,
  emptyLine,
  note,
  pendingKey,
}: Props) {
  return (
    <div data-slot="install-workflow-picker" className="flex flex-col gap-3">
      <div
        data-slot="install-workflow-picker-sources"
        className="flex gap-2"
        role="group"
        aria-label="Workflow source"
      >
        {sources.map((option) => (
          <Button
            key={option.id}
            type="button"
            variant="toggle"
            size="xs"
            shape="sharp"
            data-slot="install-workflow-picker-source"
            aria-pressed={search.source === option.id}
            onClick={() => search.setSource(option.id)}
          >
            {option.label}
          </Button>
        ))}
      </div>
      <Input
        id="install-workflow-search"
        size="small"
        label="Search workflows"
        hideLabel
        placeholder={placeholder}
        value={search.searchQuery}
        onChange={(event) => search.setSearchQuery(event.target.value)}
        wrapperClassName="!mb-0"
        data-slot="install-workflow-picker-search"
      />
      {search.isSearching ? (
        <div className="py-2">
          <Text
            variant="small"
            data-slot="install-workflow-picker-status"
            tone="muted"
            align="center"
          >
            Searching…
          </Text>
        </div>
      ) : search.isError ? (
        <div
          role="alert"
          className="flex items-center justify-center gap-3 py-2"
        >
          <Text variant="small" tone="muted">
            Couldn&apos;t load these workflows.
          </Text>
          <Button variant="secondary" size="small" onClick={search.retry}>
            Try again
          </Button>
        </div>
      ) : options.length === 0 ? (
        <div className="py-2">
          <Text
            variant="small"
            data-slot="install-workflow-picker-empty"
            tone="muted"
            align="center"
          >
            {emptyLine}
          </Text>
        </div>
      ) : (
        <div
          data-slot="install-workflow-picker-list"
          className="divide-y divide-separator overflow-hidden rounded-lg border border-border-base/80"
        >
          {options.map((option) => (
            <div
              key={option.key}
              data-testid="install-workflow-option"
              data-slot="install-workflow-picker-option"
              className="flex items-center gap-3 px-3.5 py-2.5 transition-colors hover:bg-surface-muted"
            >
              <WorkflowTile imageUrl={option.imageUrl} />
              <div
                data-slot="install-workflow-picker-option-text"
                className="min-w-0 flex-1"
              >
                <Text
                  variant="body"
                  weight="medium"
                  data-slot="install-workflow-picker-option-title"
                  className="truncate"
                >
                  {option.name}
                </Text>
                <Text
                  variant="small"
                  data-slot="install-workflow-picker-option-subtitle"
                  tone="muted"
                  className="truncate"
                >
                  {option.subtitle}
                </Text>
              </div>
              <Button
                variant="secondary"
                size="small"
                data-slot="install-workflow-picker-option-install"
                aria-label={`Install ${option.name}`}
                loading={pendingKey === option.key}
                disabled={pendingKey !== null}
                onClick={option.onInstall}
              >
                Install
              </Button>
            </div>
          ))}
        </div>
      )}
      {search.hasMore && !search.isError ? (
        <Button
          variant="secondary"
          size="small"
          loading={search.isLoadingMore}
          data-slot="install-workflow-picker-load-more"
          onClick={search.loadMore}
        >
          Load more workflows
        </Button>
      ) : null}
      {note ? (
        <Text variant="small" tone="muted">
          {note}
        </Text>
      ) : null}
    </div>
  );
}
