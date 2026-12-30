/** The band `CopilotPage` draws under a phone's floating controls, over what
 *  scrolls up on a new chat's page. It has no height where it isn't shown. */
export const FLOATING_CONTROLS_BAND_ID = "floating-controls-band";

// The band's height, and the room a page that scrolls under it leaves for it.
// Below md only: from there up the sidebar shows and nothing floats. The two
// change together.
export const FLOATING_CONTROLS_BAND_CLASS = "h-16 md:hidden";
export const CLEAR_OF_BAND_CLASS = "max-md:scroll-pt-16";

/** The `data-slot` of the box a new chat's page scrolls in. */
export const HOME_SCROLLER = "home-scroller";
