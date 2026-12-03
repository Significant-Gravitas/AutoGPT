"use client";

import type { ImportPreview } from "@/app/api/__generated__/models/importPreview";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Select } from "@/components/atoms/Select/Select";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useRef } from "react";
import { PreviewTable } from "./components/PreviewTable";
import { NO_KEY } from "./helpers";
import { useImportCSV } from "./useImportCSV";

interface Props {
  // Absent: the file becomes a new collection.
  collectionID?: string;
  collectionName?: string;
}

export function ImportCSV({ collectionID, collectionName }: Props) {
  const flow = useImportCSV({ collectionID, collectionName });
  const picker = useRef<HTMLInputElement>(null);
  const preview = flow.preview;
  return (
    <>
      <input
        ref={picker}
        type="file"
        accept=".csv,.tsv,.txt,text/csv,text/tab-separated-values"
        className="sr-only"
        aria-label="Choose a CSV file"
        onChange={(e) => {
          const chosen = e.target.files?.[0];
          e.target.value = "";
          flow.choose(chosen);
        }}
      />
      <Button
        size="small"
        variant="outline"
        loading={flow.isPreviewing}
        onClick={() => picker.current?.click()}
      >
        Import CSV
      </Button>
      <Dialog
        controlled={{
          isOpen: flow.isOpen,
          set: (open) => (open ? undefined : flow.close()),
        }}
        styling={{ maxWidth: "56rem" }}
        title={
          collectionName ? `Import into ${collectionName}` : "Import a CSV file"
        }
      >
        <Dialog.Content>
          {preview ? (
            <div className="flex flex-col gap-4">
              <Text variant="body" tone="secondary">
                {flow.file?.name}: {preview.total.toLocaleString("en-US")}{" "}
                {preview.total === 1 ? "row" : "rows"}
                {preview.total > preview.rows.length
                  ? `, the first ${preview.rows.length} shown`
                  : ""}
                .
              </Text>
              {collectionID ? (
                <IntoExisting preview={preview} />
              ) : (
                <div className="flex flex-wrap gap-3">
                  <Input
                    id="import-name"
                    label="Collection name"
                    size="small"
                    wrapperClassName="!mb-0 min-w-56 flex-1"
                    value={flow.name}
                    onChange={(e) => flow.setName(e.target.value)}
                  />
                  <Select
                    id="import-key"
                    label="Each row is named by"
                    size="small"
                    wrapperClassName="!mb-0 min-w-56 flex-1"
                    value={flow.key}
                    onValueChange={flow.setKey}
                    options={[
                      { value: NO_KEY, label: "Nothing, every row is new" },
                      ...(preview.key_candidates ?? []).map((name) => ({
                        value: name,
                        label: name,
                      })),
                    ]}
                  />
                </div>
              )}
              <PreviewTable
                preview={preview}
                typeOf={flow.typeOf}
                setType={flow.setType}
              />
              <div className="flex justify-end gap-2">
                <Button size="small" variant="ghost" onClick={flow.close}>
                  Cancel
                </Button>
                <Button
                  size="small"
                  loading={flow.isImporting}
                  disabled={!collectionID && !flow.name.trim()}
                  onClick={flow.run}
                >
                  Import {preview.total.toLocaleString("en-US")}{" "}
                  {preview.total === 1 ? "row" : "rows"}
                </Button>
              </div>
            </div>
          ) : (
            <Skeleton className="h-48 w-full rounded-xl" />
          )}
        </Dialog.Content>
      </Dialog>
    </>
  );
}

function IntoExisting({ preview }: { preview: ImportPreview }) {
  const added = preview.columns.filter((c) => !c.field).map((c) => c.name);
  return (
    <div className="flex flex-col gap-1">
      <Text variant="body">
        {preview.key_field
          ? `Rows whose ${preview.key_field} matches a row here update it; the rest are added. An empty cell leaves a value as it is, and a value you edited yourself is kept for your review.`
          : "Every row is added, because this collection names no field that tells its rows apart."}
      </Text>
      {added.length ? (
        <Text variant="small" tone="secondary">
          New {added.length === 1 ? "field" : "fields"}: {added.join(", ")}
        </Text>
      ) : null}
    </div>
  );
}
