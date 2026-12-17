# Input data

Download the original NHF files for Nanosurf's Microscopy Hackathon 3, Challenge 1.14, from the organizers. This repository does not redistribute the raw scans.

Create a `raw/` subfolder here and place all nine files in it, without renaming them. The adjacent `manifest.json` records the exact filenames, byte sizes and SHA-256 hashes used in the experiments. Run `python reproduce.py verify` from the repository root before reconstruction.

The compatible group consists of seven PS-LDPE scans (512 × 512 pixels, 612 points/cycle, approximately 4.9 kHz, IDs S03–S09). Two scans with different sampling densities and drive frequencies are excluded by the compatibility filter. All nine originals preserve the original sorted scan IDs.
