# DamSegment provenance request

**To:** Jian Li - `jianli@ku.edu`  
**Subject:** Request for DamSegment patch provenance and class-ID mapping

Dear Dr. Li,

I am working on a research prototype for preliminary visual inspection of concrete roadside drainage canals. We are using the DamSegment detection subset from Mendeley Data (DOI: `10.17632/z5z6gtt5t4.1`, CC BY 4.0) as one of the reviewed source datasets.

We have validated the local detection release and found 1,500 640x640 image patches with matching YOLO and Pascal VOC annotations. Before creating a final train/validation/test split, could you please clarify whether the following metadata is available for the public detection patches?

1. A mapping from each detection patch filename (for example, `E (1).jpg`) to its parent full-resolution image or source scene.
2. Source-group identifiers that indicate which patches came from the same original image, inspection sequence, location, or field campaign.
3. Per-image wet/dry campaign labels, if available.
4. The authoritative mapping between annotation category IDs `0` and `1` and the damage classes (crack and spalling).
5. Any recommended leakage-safe train/validation/test split, or the procedure used to create one.

The current public files do not contain EXIF, sidecar metadata, parent-image IDs, or source-group fields, so we cannot independently guarantee source-level separation from the released patches alone. We will preserve the dataset attribution and use any metadata only for research dataset auditing and split construction.

If this metadata is not distributable, a description of the grouping procedure or a precomputed list of patch filenames per source group would still be very helpful.

Thank you for your time and for making DamSegment available under CC BY 4.0.

Best regards,  
`[Your name]`  
`[Institution / project]`  
`[Contact email]`

## References

- DamSegment Mendeley Data: https://data.mendeley.com/datasets/z5z6gtt5t4/1
- DamSegment publication: https://pmc.ncbi.nlm.nih.gov/articles/PMC13247583/
