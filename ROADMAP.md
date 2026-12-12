# MONAI Physio roadmap

Active development connects patient-specific anatomy and motion to GPU simulation, measured physiology and research tools for intervention planning. **Now** identifies the immediate focus, **Next** the following priorities, and **Later** exploratory or deferred work. These horizons carry no delivery dates. Tracking issues hold the scope, evidence and acceptance criteria.

## Now

- **MP-003 · Reusable motion-field export.** Reuse inferred displacement in landmark, surface and image workflows with known units, reference frames and phase. [#157](https://github.com/Project-MONAI/monai-physio/issues/157)
- **MP-005 · Quantitative tutorial baselines.** Compare cardiac and respiratory results across changes using versioned reference cases and justified tolerances. [#159](https://github.com/Project-MONAI/monai-physio/issues/159)
- **MP-011 · Characterize cardiac and respiratory motion.** Understand patient-level error, ejection fraction, uncertainty and failure modes before using predicted motion in intervention studies. [#165](https://github.com/Project-MONAI/monai-physio/issues/165)
- **MP-017 · Shared visualization of simulation outputs.** Inspect synchronized anatomy, displacement, pressure and flow in Python, 3D Slicer and OpenUSD viewers. [#210](https://github.com/Project-MONAI/monai-physio/issues/210)

## Next

- **MP-015 · GPU lattice Boltzmann aortic flow · P0.** Compare patient-specific rigid flow and, in a second stage, coupled wall motion against numerical and physiological references. [#208](https://github.com/Project-MONAI/monai-physio/issues/208)
- **MP-016 · Pressure-calibrated cardiac deformation · P1.** Use measured blood pressure to constrain cardiac motion and quantify agreement with independent observations. [#209](https://github.com/Project-MONAI/monai-physio/issues/209)
- **MP-009 · Simpleware meshes in Warp.** Carry labeled anatomy, units and boundary regions from a licensed mesh into a simulation. [#163](https://github.com/Project-MONAI/monai-physio/issues/163)
- **MP-010 · Learn a surrogate from Warp simulations.** Quantify speed and error on held-out flow cases using reproducible numerical training data. [#164](https://github.com/Project-MONAI/monai-physio/issues/164)
- **MP-008 · Skills for patient-specific simulation.** Invoke a reproducible CT-to-simulation workflow through an assistant with explicit inputs, outputs and permissions. [#162](https://github.com/Project-MONAI/monai-physio/issues/162)
- **MP-004 · First-run and contributor onboarding.** Reach a first supported GPU result and follow a documented path to a small contribution. [#158](https://github.com/Project-MONAI/monai-physio/issues/158)

## Later

- **MP-012 · Iterative vascular modeling.** Assess whether iterative AI improves vascular geometry or topology over a defined baseline. [#166](https://github.com/Project-MONAI/monai-physio/issues/166)
- **MP-013 · Brain CT perfusion feasibility.** Determine whether an accessible dataset and reference standard can answer a specific stroke research question. [#167](https://github.com/Project-MONAI/monai-physio/issues/167)
- **MP-014 · Alternative shape representations.** Compare representations for anatomy, correspondence and downstream motion against statistical shape fitting. [#168](https://github.com/Project-MONAI/monai-physio/issues/168)
- **MP-006 · Evaluate AI-assisted maintenance.** Measure whether assisted triage and review reduce maintainer effort while preserving correctness. [#160](https://github.com/Project-MONAI/monai-physio/issues/160)

## Proposing work

Use the existing [issue forms][new-issue] and [contributor guide][contributing].
Search existing issues/PRs first; cite an `MP-` identifier when applicable.
Describe the problem/feature and expected benefit and provide specific examples
or details regarding expected inputs, primary and secondary parameters, and
expected outputs.
Questions and early ideas can use [Discussions][discussions] where available.
Do not include private patient data in public reports.

`ROADMAP.md` is the authoritative source. The README links here and Sphinx includes
this file; edit this source rather than maintaining parallel priority lists.

[contributing]: https://github.com/Project-MONAI/monai-physio/blob/main/CONTRIBUTING.md
[new-issue]: https://github.com/Project-MONAI/monai-physio/issues/new/choose
[discussions]: https://github.com/Project-MONAI/monai-physio/discussions
