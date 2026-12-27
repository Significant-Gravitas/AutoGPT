import { render, screen } from "@/tests/integrations/test-utils";
import { fireEvent } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LeaveByPageLoad } from "../LeaveByPageLoad";

const assign = vi.fn();

beforeEach(() => {
  assign.mockReset();
  vi.spyOn(window.location, "assign").mockImplementation(assign);
});

afterEach(() => {
  vi.restoreAllMocks();
});

function renderLink(props: React.ComponentProps<"a">) {
  render(
    <>
      <LeaveByPageLoad />
      <a {...props}>
        <span>Go</span>
      </a>
    </>,
  );
  return screen.getByText("Go");
}

describe("LeaveByPageLoad", () => {
  it("opens another of the app's pages with a page load, before the link's own handler", () => {
    const onClick = vi.fn((event: React.MouseEvent) => event.defaultPrevented);
    fireEvent.click(renderLink({ href: "/signup", onClick }));

    // `Link` leaves a click alone that is already prevented.
    expect(onClick).toHaveReturnedWith(true);
    expect(assign).toHaveBeenCalledWith(`${window.location.origin}/signup`);
  });

  it("does so for a link that names its own tab", () => {
    fireEvent.click(renderLink({ href: "/signup", target: "_self" }));

    expect(assign).toHaveBeenCalledWith(`${window.location.origin}/signup`);
  });

  it.each([
    { href: "/share/other" },
    { href: "/Share/other" },
    { href: "https://pictures.example/a" },
    { href: "/signup", target: "_blank" },
    { href: "/file", download: true },
  ])("leaves %o to the browser and the app", (props) => {
    const link = renderLink(props);
    link.addEventListener("click", (event) => event.preventDefault());
    fireEvent.click(link);

    expect(assign).not.toHaveBeenCalled();
  });

  it("leaves a click meant for a new tab to the browser", () => {
    const link = renderLink({ href: "/signup" });
    link.addEventListener("click", (event) => event.preventDefault());
    fireEvent.click(link, { ctrlKey: true });

    expect(assign).not.toHaveBeenCalled();
  });
});
