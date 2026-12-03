#!/bin/bash
#SBATCH -J gen_mocks
#SBATCH -A des
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -t 12:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --cpus-per-task=128
#SBATCH --ntasks=1
#SBATCH --array=1
#SBATCH -o gen_mock_%A_%a.out
#SBATCH -e gen_mock_%A_%a.out

# One node per mock. The array indices are generator indices (keys of the private configuration file):
#
#   export ROMAN_DC2_MOCK_CONFIGS=/private/path/mock_configs.json     # outside any repository
#   export RUN_TAG=<tag>                                              # in the name of everything written
#   sbatch --array=3,7,12 Projects/roman_dc2/nersc/gen_mocks.slurm    # from the repository root
#
# Resumable: the lensing loop writes a checkpoint after every slab and finished bins are skipped. After a
# time limit, submit the same command again.
#
# Launch settings: plain srun, no OpenMP variables, no CPU binding. With OpenMP variables and
# `srun -c 256 --cpu-bind=none` the lensing loop was more than 25 times slower (nersc/CLAUDE.md).

MOCK=$SLURM_ARRAY_TASK_ID
: "${ROMAN_DC2_MOCK_CONFIGS:?set ROMAN_DC2_MOCK_CONFIGS to the private mock-configuration JSON}"
: "${RUN_TAG:?set RUN_TAG to the tag of this run}"
REPO=${LSS_FORWARD_MODEL:-$SLURM_SUBMIT_DIR}
PROJECT=$REPO/Projects/roman_dc2

cd "$REPO" || exit 1
module load python
conda activate gowerst2

echo "host $(hostname)  mock $MOCK  tag $RUN_TAG  repository $(git -C "$REPO" rev-parse --short HEAD)  started $(date)"
srun python -u "$PROJECT/make_mocks.py" "$MOCK" --site "$PROJECT/nersc/site.json" --run-tag "$RUN_TAG" $MAKE_MOCKS_OPTIONS
status=$?
echo "generator finished $(date) with exit status $status"
exit $status
