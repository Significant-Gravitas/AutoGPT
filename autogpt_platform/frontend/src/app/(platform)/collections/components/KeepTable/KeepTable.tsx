"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { type KeepSource, useKeepTable } from "./useKeepTable";

interface Props {
  source: KeepSource;
}

export function KeepTable({ source }: Props) {
  if (!useGetFlag(Flag.COLLECTIONS)) return null;
  return <KeepTableButton source={source} />;
}

function KeepTableButton({ source }: Props) {
  const keep = useKeepTable(source);
  return (
    <>
      <Button
        size="xs"
        shape="sharp"
        variant="ghost"
        className="self-start"
        onClick={() => keep.setIsOpen(true)}
      >
        Keep as a collection
      </Button>
      <Dialog
        controlled={{ isOpen: keep.isOpen, set: keep.setIsOpen }}
        styling={{ maxWidth: "28rem" }}
        title="Keep this table as a collection"
      >
        <Dialog.Content>
          <form
            className="flex flex-col gap-3"
            onSubmit={(e) => {
              e.preventDefault();
              keep.keep();
            }}
          >
            <Input
              id="keep-table-name"
              label="Collection name"
              size="small"
              wrapperClassName="!mb-0"
              value={keep.name}
              onChange={(e) => keep.setName(e.target.value)}
            />
            <div className="flex justify-end gap-2">
              <Button
                size="small"
                variant="ghost"
                type="button"
                onClick={() => keep.setIsOpen(false)}
              >
                Cancel
              </Button>
              <Button
                size="small"
                type="submit"
                loading={keep.isKeeping}
                disabled={!keep.name.trim()}
              >
                Keep
              </Button>
            </div>
          </form>
        </Dialog.Content>
      </Dialog>
    </>
  );
}
