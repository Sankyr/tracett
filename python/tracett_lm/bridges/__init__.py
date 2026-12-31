"""Real-world verification & compiler-optimization bridges (Milestone 7 Phase 7.4).

- `llvm_souper`: Direct Souper `.opt` / LLVM IR <-> TraceTT Track-A bridge, 520-target
  stratified peephole benchmark, independent Z3 + Lean 4 `bv_decide` LRAT certification,
  and `<100ms` classical-first hybrid router.
- `lean_io`: Direct Mathlib-free `.lean` <-> TraceTT Track-B bridge with clean Zone-1
  Stage-1 solving, fallback-gated Stage-2 `VerifiedLemmaBank`, and standalone `.lean`
  CLI verification (`0` trusted external axioms).
"""
