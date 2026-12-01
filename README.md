# Ring edit pilot deployment archive, November 30, 2026

The three-edit and four-edit GPU pilots used the same 380-file source archive. Its SHA-256 is `366f977f8b4776ee0ba946e165d8ec15a6fcba96043b9f6491fb37f67bdaaa3c`. The original, byte-exact compressed archive is preserved in the local DBMol retirement backup under `current-mosaic-source`.

This archival branch preserves 38 exact deployment files and two launchers that read the operator-supplied virtual environment path from `DBMOL_VENV`. The other 340 file bodies are referenced by their existing Mosaic Git blobs in [source-manifest.json](source-manifest.json). The manifest lists all 380 original paths, raw SHA-256 values, sizes and modes. Git can normalize text line endings. Recover an existing blob with `git cat-file blob <object-id>` from a complete clone; verify its original SHA-256 if recreating a historical file.

The deployed code predates the December 1 reporting fix. Use the maintained VAE branch for ongoing work. Comparisons or gate failures produced by the historical code must be interpreted using their experiment records.

## Fixed-target control

The queued fixed-target arm uses a separate 375-file source archive, SHA-256 `ba1e7a12bfb3f9ba0055268950dc06b5387d27a44a9d146c96cdc913bce04ab5`. Of its members, 373 have exactly the same raw contents as in the other two arms. The historical aromatic-margin module and checkpoint launcher are under `fixed-source/`. The public launcher uses `DBMOL_VENV`. A [separate manifest](fixed-source-manifest.json) records the exact original digest for every fixed-target source file. Both private archives are preserved byte-for-byte in the local retirement backup.
