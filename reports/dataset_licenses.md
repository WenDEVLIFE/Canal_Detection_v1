# Dataset license verification

Verified 2026-12-01 against the publishers' Mendeley Data pages.

| Local dataset | Publisher/version | DOI | License | Verification |
|---|---|---|---|---|
| `datasets/raw/damsegment/` | DamSegment, version 1 | `10.17632/z5z6gtt5t4.1` | CC BY 4.0 | [Mendeley Data](https://data.mendeley.com/datasets/z5z6gtt5t4/1) |
| `datasets/raw/bajarmasin/` | Floating Waste and Aquatic Vegetation Image Dataset from Turbid Rivers, version 2 | `10.17632/j26w4m645z.2` | CC BY 4.0 | [Mendeley Data](https://data.mendeley.com/datasets/j26w4m645z/2) |

## Important caveats

- CC BY 4.0 requires attribution; preserve the dataset title, contributors, DOI, and license notice in any redistribution or publication.
- The local Banjarmasin archive contains 570 images, while the publisher page describes 1,577 images for version 2. Treat the local copy as a subset and do not claim it is a complete mirror.
- DamSegment's page describes crack and spalling damage, but the local detection labels do not embed class names. Verify the class-ID mapping from the source documentation before training or publishing results.
- Code, pretrained weights, and deployment-library licenses remain separate from dataset licenses.
