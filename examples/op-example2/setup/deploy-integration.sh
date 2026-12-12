source /scratch/reednicolas/atlas-tmp/jobs/STREAMS/DEC9-plan/lanes/op-example2/setup/env-integration.sh /scratch/reednicolas/atlas-tmp/jobs/STREAMS/DEC9-plan/lanes/op-example2/tmp/trees/atlas-mlir
date
echo ATLAS_ROOT=$ATLAS_ROOT ATLAS_PENGUIN_ROOT=$ATLAS_PENGUIN_ROOT
timeout 1500 "$COMPILER_PYTHON" -m atlascc.cli deploy /scratch/reednicolas/atlas-tmp/jobs/STREAMS/DEC9-plan/lanes/op-example2/out/bundle -o /scratch/reednicolas/atlas-tmp/jobs/STREAMS/DEC9-plan/lanes/op-example2/out/deploy-int
echo rc=$?
date
