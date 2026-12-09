#!/bin/bash
#SBATCH -J xi_mocks
#SBATCH -A des
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -t 08:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --cpus-per-task=128
#SBATCH --ntasks=1
#SBATCH --array=1
#SBATCH -o xi_mock_%A_%a.out
#SBATCH -e xi_mock_%A_%a.out

# xi+- of generated mocks on the survey footprint, one node per mock (array indices = generator indices):
#
#   export RUN_TAG=<tag used for the generation>
#   sbatch --array=3,7,12 Projects/roman_dc2/nersc/measure_mocks.slurm     # from the repository root
#
# Same launch settings as the generation (plain srun, no OpenMP variables).

MOCK=$SLURM_ARRAY_TASK_ID
: "${RUN_TAG:?set RUN_TAG to the tag of the maps}"
REPO=${LSS_FORWARD_MODEL:-$SLURM_SUBMIT_DIR}
PROJECT=$REPO/Projects/roman_dc2

cd "$REPO" || exit 1
module load python
conda activate gowerst2

echo "host $(hostname)  mock $MOCK  tag $RUN_TAG  started $(date)"
python -c "import treecorr, healpy, healsparse; print('treecorr', treecorr.__version__, '| healsparse', healsparse.__version__)" || exit 1
srun python -u "$PROJECT/measure_2pcf.py" --mocks "$MOCK" --run-tag "$RUN_TAG" --site "$PROJECT/nersc/site.json" $MEASURE_OPTIONS
status=$?
echo "finished $(date) with exit status $status"
exit $status
