import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import {
  Attachment01Icon,
  Cancel01Icon,
  File01Icon,
} from "@hugeicons/core-free-icons";
import {
  downloadURL,
  fileRefs,
  hasPicture,
  MAX_FILES_PER_CELL,
  type FileRef,
} from "./helpers";
import { FilePicture } from "./FilePicture";
import { useFileCell } from "./useFileCell";

interface Props {
  value: unknown;
  label: string;
  readOnly: boolean;
  /** Where an added file is uploaded; without it the cell adds none. */
  collectionID?: string;
  /** The row view: a larger preview of each picture. */
  large?: boolean;
  onSave(value: unknown): Promise<boolean>;
}

export function FileCell({
  value,
  label,
  readOnly,
  collectionID,
  large = false,
  onSave,
}: Props) {
  const refs = fileRefs(value);
  const cell = useFileCell({ collectionID, refs, onSave });
  const canAdd =
    !readOnly && Boolean(collectionID) && refs.length < MAX_FILES_PER_CELL;
  return (
    <div className={cn("flex flex-wrap items-center gap-2", large && "gap-3")}>
      {refs.map((ref) => (
        <FileChip
          key={ref.file_id}
          fileRef={ref}
          large={large}
          disabled={cell.isWriting}
          onRemove={
            readOnly ? undefined : () => cell.remove(ref).then(() => undefined)
          }
          label={label}
        />
      ))}
      {!refs.length && !canAdd ? (
        <Text as="span" variant="body" tone="secondary">
          –
        </Text>
      ) : null}
      {canAdd ? (
        <>
          <input
            ref={cell.picker}
            type="file"
            className="sr-only"
            aria-label={`Choose a file for ${label}`}
            disabled={cell.isWriting || cell.uploading}
            onChange={(e) => cell.add(e.target.files)}
          />
          <Button
            size="xs"
            shape="sharp"
            variant="ghost"
            leadingIcon={Attachment01Icon}
            loading={cell.uploading}
            disabled={cell.isWriting}
            aria-label={`Add a file to ${label}`}
            withTooltip={false}
            onClick={() => cell.picker.current?.click()}
          >
            Add file
          </Button>
        </>
      ) : null}
    </div>
  );
}

function FileChip({
  fileRef,
  label,
  large,
  disabled,
  onRemove,
}: {
  fileRef: FileRef;
  label: string;
  large: boolean;
  disabled: boolean;
  onRemove?(): void;
}) {
  const width = large ? 320 : 64;
  return (
    <div className="flex max-w-full flex-col gap-1">
      {hasPicture(fileRef) ? (
        <FilePicture
          fileRef={fileRef}
          width={width}
          className={cn(
            "rounded-md object-cover",
            large ? "max-h-64 w-full max-w-80" : "size-10",
          )}
        />
      ) : null}
      <div className="flex min-w-0 items-center gap-1">
        {fileRef.removed ? (
          <Text as="span" variant="small" tone="secondary" className="truncate">
            {fileRef.name} · file removed
          </Text>
        ) : (
          <>
            <Icon icon={File01Icon} size={14} tone="muted" />
            <span className="min-w-0 truncate">
              <Link href={downloadURL(fileRef)} isExternal>
                {fileRef.name}
              </Link>
            </span>
          </>
        )}
        {onRemove ? (
          <Button
            size="icon-2xs"
            shape="sharp"
            variant="ghost"
            aria-label={`Remove ${fileRef.name} from ${label}`}
            disabled={disabled}
            onClick={onRemove}
          >
            <Icon icon={Cancel01Icon} size={12} />
          </Button>
        ) : null}
      </div>
    </div>
  );
}
