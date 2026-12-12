export TMPDIR=/scratch/reednicolas/atlas-tmp/jobs/STREAMS/DEC9-plan/lanes/op-example2/tmp/t
source /scratch/reednicolas/atlas-tmp/jobs/STREAMS/DEC9-plan/lanes/scaffold/setup/prefix/install.Lb4DBEia/env.sh
export TMPDIR=/scratch/reednicolas/atlas-tmp/jobs/STREAMS/DEC9-plan/lanes/op-example2/tmp/t
export ATLAS_PENGUIN_ROOT=/scratch/reednicolas/atlas-tmp/jobs/STREAMS/DEC9-plan/lanes/op-example2/repos/penguin-perfmodel
export ATLAS_PENGUIN_BIN=/scratch/reednicolas/atlas-tmp/jobs/STREAMS/DEC9-plan/lanes/op-example2/repos/penguin-perfmodel/target/release/npu-model-rs
export ATLAS_PENGUIN_NUMERICS_CACHE=/scratch/reednicolas/atlas-tmp/jobs/STREAMS/DEC9-plan/lanes/op-example2/tmp/numerics
date
env | grep PENGUIN
atlascc deploy /scratch/reednicolas/atlas-tmp/jobs/STREAMS/DEC9-plan/lanes/op-example2/out/bundle -o /scratch/reednicolas/atlas-tmp/jobs/STREAMS/DEC9-plan/lanes/op-example2/out/deploy-6184baa
echo rc=$?
date
