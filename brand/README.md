# Waggle brand

A honeybee with about a million neurons walks a figure of eight and tells the others where the flowers are. The mark is that dance seen from above: two open loops, and between them the one stroke that carries the message, the waggle run. It is tilted 30 degrees because in the dance the angle is the direction. It stands for a lot of intelligence in very little hardware.

## Ideas

**A. The dance as a line (chosen).** The figure of eight is drawn with a few equal strokes, and the straight middle part is a waggle in a second colour. It says what the name means and needs no bee.

**B. The dance on a pixel grid.** The same figure is plotted one pixel at a time, like a graph on a calculator screen. It points at the first target machine.

**C. One comb cell.** A single hexagon holds a tilted waggle run. It reads as "bee" at once and keeps the direction of the dance.

Sketches are in `sketches/`. A was chosen: B was too faint to see when small, and C looked like any chart badge, with a hexagon that many tech logos already use. A was then refined: tilted so it no longer reads as "00", loops opened so the run stands free, zigzag made a smooth wave so it no longer reads as a lightning bolt.

## Files

| File | Use |
|---|---|
| `logo.svg`, `logo-dark.svg` | Mark and word, for light and dark pages |
| `mark.svg`, `mark-mono.svg` | Mark alone, two colours or one |
| `icon-16.svg`, `icon.txt` | 16 x 16 program icon; both hold the same pixels |
| `social.svg`, `social.png` | 1280 x 640 GitHub preview; upload the PNG in the repository's Settings, under Social preview |

## Colours

Contrast is WCAG 2: `(L1 + 0.05) / (L2 + 0.05)`, where L is the relative luminance of the lighter (L1) and darker (L2) colour. Near-black is `#0D1117`.

| Colour | Hex | Used for | on white | on near-black |
|---|---|---|---|---|
| Ink | `#1B1B1F` | loops and word on light | 17.17 | 1.10 |
| Amber | `#C07800` | run on light, icon | 3.54 | 5.34 |
| Snow | `#F0F3F6` | loops and word on dark | 1.11 | 16.99 |
| Gold | `#F2A900` | run on dark | 2.01 | 9.42 |
| Grey | `#B6BEC8` | tagline in `social.svg` | 1.88 | 10.08 |

Amber on white passes 3:1 (graphics and large text), not 4.5:1, so never set small text in it. Ink is for light backgrounds only; Snow, Gold and Grey are for dark ones only.

## Space and size

- **Clear space:** keep a quarter of the mark's height free on all sides.
- **Smallest mark:** 16 px. At exactly 16 px use `icon-16.svg`, which is drawn for the grid.
- **Smallest logo:** 120 px wide.
- **Shape:** all lines have one width; the word uses the same width as the mark. Loop tips stop the same distance from the run.

## Do not

- Do not straighten, mirror or re-tilt the mark, or turn the run into a zigzag.
- Do not close the loops or let them touch the run.
- Do not give the loops the accent colour, or add gradients, shadows or outlines.
- Do not put the light-page logo on a dark page, or the reverse.
- Do not retype the word in a font; it is drawn as paths.
- Do not add a bee, a hexagon or a brain.
