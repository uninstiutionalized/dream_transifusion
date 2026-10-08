# Reference source

`dream_transifusion/` is a separate, ignored Git checkout of
https://github.com/uninstiutionalized/dream_transifusion, pinned for this port to
`09fd15899fb700b39dbedbb4c4fedccb4dc1631f` (2026-10-08).

The CUDA implementation lives in `../enhance_transfusion`; it does not import
or execute this checkout. The reference's Ascend backend, site paths, launch
tools and hardware instructions do not apply to the A800 workspace.

To recreate the checkout from the repository root:

```bash
git clone https://github.com/uninstiutionalized/dream_transifusion dependencies/dream_transifusion
git -C dependencies/dream_transifusion checkout 09fd15899fb700b39dbedbb4c4fedccb4dc1631f
```

See [port notes](../docs/TRANSFUSION_A800.md) for correspondence, data preparation,
training/inference commands and checkpoint compatibility.
