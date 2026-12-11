"use client";

import {
  nextRovingValue,
  rovingTabIndex,
} from "@/app/(platform)/copilot/components/ChatInput/components/ConnectionPicker/radioKeys";
import { useAddCollectionViewToPage } from "@/app/api/__generated__/endpoints/collections/collections";
import { useListPages } from "@/app/api/__generated__/endpoints/pages/pages";
import type { ResolvedPage } from "@/app/api/__generated__/models/resolvedPage";
import type { ViewSpec } from "@/app/api/__generated__/models/viewSpec";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { isComposingEvent } from "@/lib/keyboard";
import { type KeyboardEvent, useState } from "react";

interface Props {
  open: boolean;
  collectionID: string;
  spec: ViewSpec;
  onClose(): void;
}

const NEW_PAGE = "new";

/** The view as a section at the end of one of your pages, or as a new page. */
export function AddToPageDialog({ open, collectionID, spec, onClose }: Props) {
  const pages = useListPages({ query: { enabled: open, select: okData } });
  const add = useAddCollectionViewToPage();
  const [target, setTarget] = useState(NEW_PAGE);
  const [added, setAdded] = useState<ResolvedPage | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const choices = [
    { id: NEW_PAGE, title: "A new page" },
    ...(pages.data?.pages ?? []),
  ];
  const options = choices.map((page) => ({ value: page.id }));

  function moveChoice(event: KeyboardEvent<HTMLDivElement>) {
    // `event.key` goes straight into the roving helper, so composition is guarded here.
    if (isComposingEvent(event)) return;
    const to = nextRovingValue(options, target, event.key);
    if (to === null) return;
    event.preventDefault();
    setTarget(to);
    event.currentTarget
      .querySelector<HTMLElement>(`[data-page="${to}"]`)
      ?.focus();
  }

  async function submit() {
    setFailed(null);
    try {
      const response = await add.mutateAsync({
        collectionId: collectionID,
        data: { view: spec, page_id: target === NEW_PAGE ? null : target },
      });
      setAdded(response.data as ResolvedPage);
    } catch (error) {
      setFailed(
        error instanceof Error ? error.message : "Try again in a moment.",
      );
    }
  }

  function close() {
    setAdded(null);
    setFailed(null);
    onClose();
  }

  return (
    <Dialog
      controlled={{
        isOpen: open,
        set: (next) => {
          if (!next) close();
        },
      }}
      styling={{ maxWidth: "28rem" }}
      title={`Add ${spec.name} to a page`}
    >
      <Dialog.Content>
        {added ? (
          <div className="flex flex-col gap-3">
            <Text variant="body">
              Added to &ldquo;{added.title}&rdquo;. It shows the same rows, and
              keeps up as they change.
            </Text>
            <Link href={`/pages/${added.id}`}>Open the page</Link>
          </div>
        ) : (
          <div className="flex flex-col gap-2">
            <div
              role="radiogroup"
              aria-label="Page"
              className="flex flex-col gap-1"
              onKeyDown={moveChoice}
            >
              {choices.map((page) => (
                <Button
                  key={page.id}
                  role="radio"
                  aria-checked={target === page.id}
                  data-page={page.id}
                  tabIndex={rovingTabIndex(options, { value: page.id }, target)}
                  size="row"
                  shape="soft"
                  variant={target === page.id ? "secondary" : "ghost"}
                  className="justify-start"
                  onClick={() => setTarget(page.id)}
                >
                  {page.title}
                </Button>
              ))}
            </div>
            {failed ? (
              <Text variant="small" tone="error">
                {failed}
              </Text>
            ) : null}
            <div className="flex justify-end gap-2">
              <Button variant="secondary" onClick={close}>
                Cancel
              </Button>
              <Button loading={add.isPending} onClick={submit}>
                Add
              </Button>
            </div>
          </div>
        )}
      </Dialog.Content>
    </Dialog>
  );
}
