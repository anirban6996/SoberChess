# Where the numbers come from

Every tunable constant in `src/` carries an `origin:` tag in its comment, so
you can always tell which numbers are SoberChess's own and which came from
somewhere else.

| Tag | Meaning | What to do with it |
|---|---|---|
| `origin: copied — <source>` | Taken from a published engine, article or wiki, value for value or nearly | Replace it: tune it, or derive our own |
| `origin: guess` | Picked by hand, never tested | Tune it or test it with SPRT |
| `origin: derived — <reason>` | Follows from something we control (a range, a sum, an order) | Leave it unless the reason changes |
| `origin: measured — <how>` | Came out of Texel tuning, an SPRT match or a timing run | Re-measure when things change |
| `origin: algorithm — <name>` | Part of a published algorithm (e.g. a PRNG's constants) | Never tune: changing it breaks the algorithm |

List what's left to replace:

```sh
grep -rn "origin: copied" src/
grep -rn "origin: guess" src/
```

## Rules

- A new constant gets a tag when it's written. A constant with no tag counts
  as `copied` until someone checks it.
- Code written with Claude follows the same rules. If a value might be
  remembered from another engine, it's tagged `copied` with the source, even
  if only suspected. `guess` means "no source recognised", which isn't proof
  of none.
- Ideas are not numbers. Using a known technique (alpha-beta, null-move
  pruning, an NNUE accumulator) is fine; name it in the comment. Its
  constants still need their own tag.
- When Texel tuning or an SPRT match replaces a value, change its tag to
  `measured` and say how.

## NNUE

The network is built from scratch: weights start random and are trained only
on SoberChess's own self-play games. No pretrained network and no outside
training data. Its quantisation scales and output scale are `derived`, with
the working written in the code.
