# IWHR floater -> YOLO conversion report

- Packages: `/home/administrator/iwr_dl/extracted/IWHR_AI_Lable_Floater_V1-package1`, `/home/administrator/iwr_dl/extracted2/IWHR_AI_Lable_Floater_V1-package2`
- Output: `/mnt/c/Users/Administrator/PycharmProjects/Canal_Detection_v1/datasets/processed/waste_iwhr`
- Class: `0: floater` (single class)
- dHash grouping: 8x8, Hamming <= 6, union-find, atomic group split
- Split seed: 42 (seeded group shuffle, cumulative 80/10/10 image boundaries)

## Images and boxes

| split | images | boxes | groups | images in multi-image groups |
|---|---:|---:|---:|---:|
| train | 2402 | 18944 | 1168 | 1665 |
| val | 298 | 2293 | 149 | 211 |
| test | 300 | 2452 | 128 | 223 |
| **total** | **3000** | **23689** | **1445** | **2099** |

- Boxes in the source XML: 23692
- Boxes kept: 23689
- Boxes dropped (zero area after clipping): 3
- Boxes clipped to the image bounds: 102
- Boxes dropped for an unknown class name: 0
- Boxes dropped as unparsable: 0
- Images excluded for having zero valid boxes: 0
- Corrupt or unreadable files: 0
- XML/image size mismatches: 0
- Exact duplicate images (sha256, not removed): 0

## Perceptual groups

- Groups: 1445
- Multi-image groups: 544
- Images inside multi-image groups: 2099
- Largest group: 41 images (g0279)
- Singletons: 901

## Group size distribution

| group size | groups |
|---:|---:|
| 1 | 901 |
| 2 | 239 |
| 3 | 136 |
| 4 | 45 |
| 5 | 41 |
| 6 | 25 |
| 7 | 12 |
| 8 | 11 |
| 9 | 8 |
| 10 | 7 |
| 11 | 4 |
| 12 | 3 |
| 13 | 1 |
| 14 | 2 |
| 15 | 2 |
| 19 | 1 |
| 20 | 1 |
| 21 | 2 |
| 26 | 1 |
| 29 | 1 |
| 36 | 1 |
| 41 | 1 |

## Image sizes

| width x height | images |
|---|---:|
| 1080x1920 | 2 |
| 1920x1080 | 2934 |
| 1920x880 | 1 |
| 3840x2160 | 54 |
| 880x1920 | 9 |

## Split integrity

Every `group_id` occurs in exactly one split; verification re-reads the written
labels and the manifest rather than trusting the conversion pass.
