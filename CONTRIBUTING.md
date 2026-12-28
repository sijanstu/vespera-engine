# Contributing to VESPERA ENGINE

Thanks for helping build the engine. The project is a **dual-core engine**:

- **Blood organs** (`math`, `ecs`, `sim`, `physics`, `particles`, `render`, `world`, `bridge`, `studio`) are the
  deterministic brain, compiled to native and WebAssembly. Simulation stays integer-exact and property-tested.
- **`retina`** is the WebGL2 GPU backend that paints the worlds Blood generates.

## Setup

```sh
# Blood compiler (v0.0.25) and lld for WebAssembly linking
export PATH="/opt/homebrew/opt/lld/bin:$HOME/.blood/bin:$PATH"

make check      # blood check across the workspace
make test       # property-based tests (verify)
make lint       # style and reachability checks
make world      # rebuild retina/world.wasm from Blood
make serve      # serve retina/ on http://localhost:5181
```

## Rules

1. **Determinism**: `math`, `ecs`, `sim`, `physics`, `particles`, `world` must not use wall-clock time, hidden
   randomness or floating-point accumulation in the fixed-step simulation. Use `math.Rng`, `math.isqrt`, Q8 fixed
   point (`math.ONE = 256`). Presentation (`render`, `retina`) is the only float/screen-space layer.
2. **Ownership & effects**: follow Blood conventions — `let` is mutable, no `let mut`, pass `mut`/`move` at call sites,
   `@overflow(wrap)` on hash functions, `///` doc comments must touch their item.
3. **Organ boundaries**: a package depends only on lower organs (`math → ecs → sim → physics → particles → render`;
   `math → world → bridge`; `retina` consumes only the WASM ABI). Talk through published functions, not internals.
4. **Tests come with features**: add `*_tests.blood` using `verify.property(seed:, trials:) { mut t => ... }` for
   invariants, determinism and bounds. `make test` must stay green.
5. **Lint clean**: `make lint` must report 0 findings. Add rules to `blood-lint.json` only with a written reason.
6. **Worlds are data**: new environments go in `world/presets.blood`; new prop types in `world/scatter.blood` +
   `retina/renderer.js` `buildPropGeos()`.
7. **WASM ABI is a contract**: bumping/breaking an export in `bridge/api.blood` requires updating `AGENTS.md` and
   `retina/renderer.js` in the same change.
8. **Generated files**: never commit `retina/world.wasm` (built by `make world`) or anything listed in `.gitignore`.

## Commits & pull requests

- One logical change per commit, concise one-line subject (imperative mood), no attribution trailers.
- Before opening a PR: `make check test lint`, plus a screenshot when visuals change.
- Describe *what* and *why* in the PR body; link related issues.
- Keep diffs focused; propose refactors separately.

## Reporting issues

Include: engine commit, Blood version (`blood --version`), macOS/Linux/browser info, steps to reproduce, and
console output. For visual issues, attach a screenshot and the active world preset + seed.
