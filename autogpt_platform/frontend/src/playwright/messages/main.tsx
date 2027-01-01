import { useState } from "react";
import { createRoot } from "react-dom/client";
import { toast as sonner } from "sonner";

import "@/app/globals.css";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Link } from "@/components/atoms/Link/Link";
import {
  DialogContent,
  DialogTitle,
  Dialog as PlainDialog,
} from "@/components/molecules/Dialog/components/DialogPrimitives";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Popover,
  PopoverAnchor,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import {
  Sheet,
  SheetContent,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { toast } from "@/components/molecules/Toast/use-toast";

const params = new URLSearchParams(location.search);
const kind = params.get("kind");
const offlineAt = params.get("offline");

function Fixture() {
  const [open, setOpen] = useState(true);
  const [name, setName] = useState("");
  const [undone, setUndone] = useState(0);
  const [isInnerOpen, setIsInnerOpen] = useState(false);

  function handleSave() {
    if (offlineAt) {
      const offline = sonner("You're offline", {
        position: offlineAt === "top" ? "top-center" : undefined,
        duration: Infinity,
      });
      window.addEventListener("online", () => sonner.dismiss(offline));
    }
    toast({
      // Only the test about its time lets it go by itself.
      duration: params.has("goes") ? undefined : Infinity,
      title: "Saved",
      description: (
        <Link href="#read-more" tone="on-color">
          Read more
        </Link>
      ),
      action: (
        <Button size="small" onClick={() => setUndone((count) => count + 1)}>
          Undo
        </Button>
      ),
    });
  }

  const form = (
    <div className="flex flex-col gap-3">
      <Input
        id="name"
        label="Name"
        value={name}
        onChange={(event) => setName(event.target.value)}
      />
      {params.has("note") && <Input id="note" label="Note" />}
      <Button onClick={handleSave} disabled={params.has("once") && undone > 0}>
        Save
      </Button>
    </div>
  );

  return (
    <>
      <output aria-label="Open">{open ? "yes" : "no"}</output>
      <output aria-label="Undone">{undone}</output>
      {kind === "page" ? (
        <main className="h-[400vh]">{form}</main>
      ) : kind === "sheet" ? (
        <Sheet open={open} onOpenChange={setOpen}>
          <SheetContent aria-describedby={undefined}>
            <SheetTitle>A form</SheetTitle>
            {form}
          </SheetContent>
        </Sheet>
      ) : kind === "plain" ? (
        <PlainDialog open={open} onOpenChange={setOpen}>
          <DialogContent>
            <DialogTitle>A form</DialogTitle>
            {form}
          </DialogContent>
        </PlainDialog>
      ) : kind === "popover" ? (
        <Popover open={open} onOpenChange={setOpen} modal>
          <PopoverAnchor className="mx-auto mt-40 w-72" />
          <PopoverContent aria-label="A form">{form}</PopoverContent>
        </Popover>
      ) : (
        <Dialog title="A form" controlled={{ isOpen: open, set: setOpen }}>
          <Dialog.Content>
            {form}
            {kind === "dialog-with-another" && (
              <>
                <Button onClick={() => setIsInnerOpen(true)}>Another</Button>
                <Dialog
                  title="Another one"
                  controlled={{ isOpen: isInnerOpen, set: setIsInnerOpen }}
                >
                  <Dialog.Content>Nothing to fill in</Dialog.Content>
                </Dialog>
              </>
            )}
            {kind === "dialog-with-hint" && (
              <Popover>
                <PopoverTrigger>Hint</PopoverTrigger>
                <PopoverContent
                  onOpenAutoFocus={(event) => {
                    if (params.has("quiet")) event.preventDefault();
                  }}
                >
                  Any name will do
                </PopoverContent>
              </Popover>
            )}
          </Dialog.Content>
        </Dialog>
      )}
      <Toaster />
    </>
  );
}

createRoot(document.getElementById("root")!).render(<Fixture />);
