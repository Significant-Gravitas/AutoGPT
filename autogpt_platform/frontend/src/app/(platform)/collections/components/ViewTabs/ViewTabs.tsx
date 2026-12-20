"use client";

import type { CollectionView } from "@/app/api/__generated__/models/collectionView";
import type { ViewSpec } from "@/app/api/__generated__/models/viewSpec";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import {
  Delete02Icon,
  MoreHorizontalIcon,
  PencilEdit02Icon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import { useState } from "react";
import { AddToPageDialog } from "../AddToPageDialog/AddToPageDialog";
import { NameDialog } from "./components/NameDialog";
import { useViewTabs } from "./useViewTabs";

interface Props {
  collectionID: string;
  collectionName: string;
  views: CollectionView[];
  spec: ViewSpec;
  view: CollectionView | null;
  changed: boolean;
  open(view: CollectionView | null): void;
}

export function ViewTabs(props: Props) {
  const { collectionID, views, spec, view, changed, open } = props;
  const tabs = useViewTabs({ collectionID, spec, view, open });
  const [naming, setNaming] = useState<"new" | "rename" | null>(null);
  const [adding, setAdding] = useState(false);
  return (
    <div
      className="flex flex-wrap items-center gap-1.5"
      role="group"
      aria-label="Views"
    >
      <Tab label="All rows" on={view === null} onClick={() => open(null)} />
      {views.map((saved) => (
        <Tab
          key={saved.id}
          label={saved.name}
          on={view?.id === saved.id}
          onClick={() => open(saved)}
        />
      ))}
      {changed && view ? (
        <Button
          size="xs"
          shape="sharp"
          variant="outline"
          loading={tabs.isSaving}
          onClick={() => tabs.updateView()}
        >
          Update {view.name}
        </Button>
      ) : null}
      {changed ? (
        <Button
          size="xs"
          shape="sharp"
          variant="ghost"
          leadingIcon={PlusSignIcon}
          onClick={() => setNaming("new")}
        >
          Save as view
        </Button>
      ) : null}
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button
            size="icon-xs"
            shape="sharp"
            variant="ghost"
            aria-label={`${view?.name ?? "All rows"} actions`}
          >
            <Icon icon={MoreHorizontalIcon} size={16} />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="start" className="w-48">
          <DropdownMenuItem onSelect={() => setAdding(true)}>
            <Icon icon={PlusSignIcon} size={16} className="mr-2" />
            Add to a page
          </DropdownMenuItem>
          {view ? (
            <>
              <DropdownMenuItem onSelect={() => setNaming("rename")}>
                <Icon icon={PencilEdit02Icon} size={16} className="mr-2" />
                Rename view
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={() => tabs.deleteView()}>
                <Icon icon={Delete02Icon} size={16} className="mr-2" />
                Delete view
              </DropdownMenuItem>
            </>
          ) : null}
        </DropdownMenuContent>
      </DropdownMenu>
      <NameDialog
        open={naming !== null}
        title={naming === "rename" ? "Rename view" : "Save as view"}
        initial={naming === "rename" ? (view?.name ?? "") : ""}
        isSaving={tabs.isSaving}
        onCancel={() => setNaming(null)}
        onSave={async (name) => {
          const saved =
            naming === "rename"
              ? await tabs.updateView(name)
              : await tabs.saveAs(name);
          if (saved) setNaming(null);
        }}
      />
      {/* Mounted only while open, so an add answering after Cancel can't show next time. */}
      {adding ? (
        <AddToPageDialog
          open={adding}
          collectionID={collectionID}
          spec={{ ...spec, name: view?.name ?? props.collectionName }}
          onClose={() => setAdding(false)}
        />
      ) : null}
    </div>
  );
}

function Tab({
  label,
  on,
  onClick,
}: {
  label: string;
  on: boolean;
  onClick(): void;
}) {
  return (
    <Button
      size="xs"
      shape="sharp"
      variant={on ? "secondary" : "ghost"}
      aria-pressed={on}
      onClick={onClick}
    >
      {label}
    </Button>
  );
}
