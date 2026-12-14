// The loader is a square grid of slabs seen from an isometric corner: each
// cell steps half a tile sideways and a little down, so the square reads as a
// diamond. Sizes are in pixels.
export const GRID_SIZE = 5;

// A slab's top face is a diamond this wide and tall; its sides hang below.
export const TILE = { halfWidth: 18, halfHeight: 10, depth: 8 } as const;

// Cells sit further apart than a tile is wide, which leaves the gaps the wave
// shows through.
const CELL = { halfWidth: 22, halfHeight: 13 } as const;

// How far a slab lifts at the top of the wave; the `block-rise` keyframes in
// tailwind.config.ts move by the same amount.
const RISE = 12;
const WAVE_STEP_MS = 110;
const WAVE_PERIOD_MS = 1800;

export const TILE_WIDTH = TILE.halfWidth * 2;
export const TILE_HEIGHT = TILE.halfHeight * 2 + TILE.depth;

export const GRID_WIDTH = (GRID_SIZE - 1) * 2 * CELL.halfWidth + TILE_WIDTH;
export const GRID_HEIGHT =
  (GRID_SIZE - 1) * 2 * CELL.halfHeight + TILE_HEIGHT + RISE;

export interface GridBlock {
  key: string;
  left: number;
  top: number;
  delayMs: number;
}

/** Every slab, furthest first, so a nearer one is drawn over the ones behind
 *  it. The wave starts at the far corner and crosses to the near one. */
export function gridBlocks(): GridBlock[] {
  const blocks: GridBlock[] = [];
  for (let row = 0; row < GRID_SIZE; row++) {
    for (let column = 0; column < GRID_SIZE; column++) {
      const depth = row + column;
      blocks.push({
        key: `${row}-${column}`,
        left: (column - row + GRID_SIZE - 1) * CELL.halfWidth,
        top: depth * CELL.halfHeight + RISE,
        // Never positive: a slab late in the wave starts part-way through its
        // loop instead of standing still until its turn comes.
        delayMs: depth * WAVE_STEP_MS - WAVE_PERIOD_MS,
      });
    }
  }
  return blocks.sort(
    (left, right) => left.top - right.top || left.left - right.left,
  );
}

function points(...pairs: [number, number][]) {
  return pairs.map((pair) => pair.join(",")).join(" ");
}

const { halfWidth: w, halfHeight: h, depth: d } = TILE;

export const TILE_FACES = {
  top: points([w, 0], [2 * w, h], [w, 2 * h], [0, h]),
  left: points([0, h], [w, 2 * h], [w, 2 * h + d], [0, h + d]),
  right: points([w, 2 * h], [2 * w, h], [2 * w, h + d], [w, 2 * h + d]),
};
