"use client";
import { Button } from "@/components/atoms/Button/Button";
import { FileInput } from "@/components/atoms/FileInput/FileInput";
import { Input } from "@/components/atoms/Input/Input";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { TabsLineContent } from "@/components/molecules/TabsLine/TabsLine";
import { TeamsNotLoaded } from "@/components/contextual/TeamPicker/TeamsNotLoaded";
import { useExternalWorkflowTab } from "./useExternalWorkflowTab";

const N8N_EXAMPLES = [
  { label: "Build Your First AI Agent", url: "https://n8n.io/workflows/6270" },
  { label: "Interactive AI Chat Agent", url: "https://n8n.io/workflows/5819" },
];

type ExternalWorkflowTabProps = {
  importWorkflow: ReturnType<typeof useExternalWorkflowTab>;
};

export default function ExternalWorkflowTab({
  importWorkflow,
}: ExternalWorkflowTabProps) {
  return (
    <TabsLineContent value="platform">
      <p className="mb-4 text-body text-foreground-tertiary">
        Upload a workflow exported from n8n, Make.com, Zapier, or any other
        platform. Otto will convert it into an AutoGPT workflow for you.
      </p>
      <FileInput
        mode="base64"
        value={importWorkflow.fileValue}
        onChange={importWorkflow.setFileValue}
        accept=".json,application/json"
        placeholder="Workflow file (n8n, Make.com, Zapier, ...)"
        maxFileSize={10 * 1024 * 1024}
        showStorageNote={false}
        className="mt-2 mb-4"
      />
      {importWorkflow.teamsFailed && (
        <TeamsNotLoaded onRetry={importWorkflow.retryTeams} className="mb-4" />
      )}
      <Button
        type="button"
        variant="primary"
        className="w-full"
        disabled={
          !importWorkflow.fileValue ||
          importWorkflow.isSubmitting ||
          !importWorkflow.isReady
        }
        onClick={() => importWorkflow.submitWithMode("file")}
      >
        {importWorkflow.submittingMode === "file" ? (
          <div className="flex items-center gap-2">
            <LoadingSpinner size="small" />
            <span>Importing...</span>
          </div>
        ) : (
          "Import to Otto"
        )}
      </Button>

      <div className="my-5 flex items-center gap-3">
        <div className="h-px flex-1 bg-surface-active" />
        <span className="text-caption text-foreground-subtle">
          or import from URL
        </span>
        <div className="h-px flex-1 bg-surface-active" />
      </div>

      <div className="mb-3 flex flex-wrap gap-2">
        {N8N_EXAMPLES.map((p) => (
          <button
            key={p.label}
            type="button"
            disabled={importWorkflow.isSubmitting}
            onClick={() => importWorkflow.setUrlValue(p.url)}
            className="rounded-pill border border-border-base px-3 py-1 text-caption text-foreground-secondary hover:border-brand hover:text-brand-hover disabled:opacity-50"
          >
            {p.label}
          </button>
        ))}
      </div>
      <Input
        id="template-url"
        value={importWorkflow.urlValue}
        onChange={(e) => importWorkflow.setUrlValue(e.target.value)}
        label="Workflow URL"
        placeholder="https://n8n.io/workflows/1234"
        className="mb-4 w-full"
      />
      <Button
        type="button"
        variant="primary"
        className="w-full"
        disabled={
          !importWorkflow.urlValue ||
          importWorkflow.isSubmitting ||
          !importWorkflow.isReady
        }
        onClick={() => importWorkflow.submitWithMode("url")}
      >
        {importWorkflow.submittingMode === "url" ? (
          <div className="flex items-center gap-2">
            <LoadingSpinner size="small" />
            <span>Importing...</span>
          </div>
        ) : (
          "Import from URL"
        )}
      </Button>
    </TabsLineContent>
  );
}
