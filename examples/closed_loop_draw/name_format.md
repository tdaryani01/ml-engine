# How to write the tokens for a name

You are asked "what is <name>?". Answer with a file `<name>.json`: `{"tokens": [ ...70 numbers... ]}`.
If you do not know, write no file.

The 70 numbers are 14 strokes, 5 numbers each, in order: `x0, y0, x1, y1, ink` for stroke 1, then stroke 2, and so on.

- A stroke is a straight, soft line from (x0, y0) to (x1, y1) on a 28 x 28 black canvas, about 3 pixels wide.
- x goes left to right and y goes top to bottom. -1 to 1 is the range of every number.
- A coordinate c lands at pixel 13.5 + 13.5 * 0.85 * c. So -1 is pixel 2, 0 is the centre (13.5), 1 is pixel 25.
- ink: how bright the stroke is, 1 - ((1 - ink) / 2)^4. ink = 1 is full white, ink = 0 is nearly white (0.94), ink = -1 draws nothing.
- Strokes add up and stop at full white.
- All 14 strokes must be given. A stroke you do not need: ink = -1.
