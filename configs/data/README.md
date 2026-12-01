# Active training data

Current inventory sizes, local paths, dynamic batches and exposure comparisons
are documented in [the data guide](../../docs/DATA_RECIPE.md).

`emilia_ovrl340_noise_full.yaml` is the only approved data recipe for new
training jobs. It contains:

- Emilia selected clean speech, retained with strict DNSMOS OVRL `> 3.40` and
  the packed `0.5–30 s` duration inventory;
- clean sources are sampled with the CFM `dynamic_frames` sampler using retained
  duration hours as source weights; each training chunk is capped at `10 s` and
  batches are duration sorted before shuffling;
- the combined DNS, DEMAND, ESC-US and Sound of Traffic noise manifest;
- DNS RIRs as the only RIR source.

The other data recipes are historical alternatives. They are kept under
`configs/data/archive/` so old run records remain reproducible, but they must
not be selected for new training. Dataset availability and the exact screening
rules are recorded in [`dataset_registry.yaml`](dataset_registry.yaml).

Do not add MLS, LibriTTS-R, VCTK, FSD50K, WHAM!, MusicCaps, ESC-50 or another
noise source to the active recipe without creating a separately named recipe
and registering the experiment.
