# MONAI Physio roadmap

## Strategy: personalized physiological simulation

The central mission of MONAI Physio is personalized physiological simulation from medical images: an open-source platform for personalized physiological digital twins built from medical imaging, physiological AI and accelerated numerical simulation. It is meant as a common platform where researchers can use existing simulation technologies, develop new ones, generate training datasets, train AI models, personalize simulations and evaluate their predictions. See [Personalized Physiological Simulation](https://project-monai.github.io/monai-physio/personalized_simulation.html). The central challenge is recovering an individual's physiological state from incomplete observations, and using it to initialize, calibrate and update predictive simulations. These are proposed directions; items below describe goals, not existing capabilities.

- **Forward modeling:** physiological parameters → simulation → motion and function → medical images and signals.
- **Inverse modeling:** medical images and signals → estimated parameters → personalized simulation → predicted observations → comparison with the patient → refinement.

Differentiating through parts of this loop is a strategic capability. Conventional numerical simulation, physics-informed AI, learned surrogates and hybrids are all supported, across an extensible ecosystem of independent simulation, image-formation and AI frameworks; no single package is the foundation, and simulators need not be differentiable. Training-time model development ([MP-027](https://github.com/Project-MONAI/monai-physio/issues/236)) is kept separate from inference-time personalization ([MP-026](https://github.com/Project-MONAI/monai-physio/issues/235), [MP-028](https://github.com/Project-MONAI/monai-physio/issues/237)), and learned priors from patient-specific evidence.

## Now

- **MP-003 · Export inferred deformation vectors and fields.** Reuse predicted motion in downstream analysis. [#157](https://github.com/Project-MONAI/monai-physio/issues/157)
- **MP-011 · Physiological validation of cardiac and respiratory motion models.** Establish the accuracy of the motion models and quantify the uncertainty of their predictions, against patient observations and several independent simulators, including cross-simulator generalization, and separate verification, synthetic benchmarking and clinical validation. [#165](https://github.com/Project-MONAI/monai-physio/issues/165)
- **MP-017 · Shared visualization framework.** Inspect motion, flow and wall deformation on a common timeline in Python, 3D Slicer and OpenUSD/Omniverse, including observed versus simulated results, residuals and uncertainty. [#210](https://github.com/Project-MONAI/monai-physio/issues/210)
- **MP-018 · AI-driven tracing of vessel and airway trees.** Turn the vessels and airways of the lung and other organs into connected trees, with arteries, veins and airways distinguished. [#218](https://github.com/Project-MONAI/monai-physio/issues/218)
- **MP-019 · Flow simulation in vascular networks.** Approximate the effects of stroke, clot removal, embolization and similar events on pressure and flow. [#219](https://github.com/Project-MONAI/monai-physio/issues/219)
- **MP-021 · Interactive real-time blood flow.** Interact with blood flow as it runs, and insert flow diverters and other devices. [#221](https://github.com/Project-MONAI/monai-physio/issues/221)
- **MP-022 · 3D Slicer extensions (ongoing).** Use the major capabilities of MONAI Physio in Slicer, with a general-purpose Omniverse/Newton viewer for USD. [#222](https://github.com/Project-MONAI/monai-physio/issues/222)
- **MP-023 · USDMedical schema.** Inform patient-specific physiological simulations and store their anatomy, images, parameters, results and provenance in an extensible representation that several simulation frameworks can share. [#217](https://github.com/Project-MONAI/monai-physio/pull/217) is a proposal for community review. [#223](https://github.com/Project-MONAI/monai-physio/issues/223)
- **MP-026 · Differentiable image formation for personalized physiological simulation.** Personalize simulations by comparing images and signals simulated from any framework or surrogate with a patient's observations and optimizing the physiological parameters, keeping physiological and imaging parameters distinct. [#235](https://github.com/Project-MONAI/monai-physio/issues/235)
- **MP-027 · Simulation-based training and synthetic physiological datasets.** Train physiological AI models on real data and on simulations from several independent simulators, including leave-one-simulator-out evaluation, with reproducible provenance and splits by independent anatomy and patient. [#236](https://github.com/Project-MONAI/monai-physio/issues/236)
- **MP-028 · Multimodal physiological inference from sparse patient observations.** Estimate personalized 3D+t motion and function from a static 3D scan, 2D+t views and physiological traces, and learn what each observation adds. [#237](https://github.com/Project-MONAI/monai-physio/issues/237)

## Next

- **MP-010 · AI surrogates for physiological flow.** Estimate flow without running a full simulation, trained on multi-fidelity and independent simulations and evaluated on held-out anatomies. [#164](https://github.com/Project-MONAI/monai-physio/issues/164)
- **MP-020 · Cardiac disease from expected versus observed motion.** Localize scar, ischemia, left bundle branch block and other focal and diffuse functional changes, using controlled simulated abnormalities to study sensitivity and identifiability. [#220](https://github.com/Project-MONAI/monai-physio/issues/220)
- **MP-024 · Brain perfusion as advection and diffusion.** Model brain perfusion from CT perfusion images, including the vascular networks that supply the tissue. [#224](https://github.com/Project-MONAI/monai-physio/issues/224)
- **MP-025 · Multi-system cardiac and respiratory motion.** Model the motion of heart, lungs and vessels together, informed by patient data, physiological traces and sparse dynamic observations. [#225](https://github.com/Project-MONAI/monai-physio/issues/225)
- **MP-029 · Interoperability with physiological simulations and image generators.** Exchange simulation data between independent simulation methods and image generators, so that externally generated data can be used without the originating simulator, through optional adapters and file-based interfaces. [#238](https://github.com/Project-MONAI/monai-physio/issues/238)

## Proposing work

Use the existing [issue forms][new-issue] and [contributor guide][contributing].
Search [existing issues][issues] and PRs first; cite an `MP-` identifier when applicable.
Describe the problem/feature and expected benefit and provide specific examples
or details regarding expected inputs, primary and secondary parameters, and
expected outputs.
Questions and early ideas can use [Discussions][discussions] where available.
Do not include private patient data in public reports.

`ROADMAP.md` is the authoritative source. The README links here and Sphinx includes
this file; edit this source rather than maintaining parallel priority lists.

[contributing]: https://github.com/Project-MONAI/monai-physio/blob/main/CONTRIBUTING.md
[issues]: https://github.com/Project-MONAI/monai-physio/issues/views/MDQ6VmlldzQ2MDQ2
[new-issue]: https://github.com/Project-MONAI/monai-physio/issues/new/choose
[discussions]: https://github.com/Project-MONAI/monai-physio/discussions
