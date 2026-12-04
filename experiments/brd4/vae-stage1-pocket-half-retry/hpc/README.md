# DTU HPC

[prepare-release.sh](prepare-release.sh) authenticates and copies the parent
release into a fresh attempt, applies the patch, derives arm configs, and
records an archive and source hashes. It performs preparation only.
[run-array.lsf](run-array.lsf) runs Stage 1 on an allocated GPU through the
previous sweep's Python environment. See the run record for both commands.
