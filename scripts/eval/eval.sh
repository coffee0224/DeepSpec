# Local launch mirrors the repo's node launcher, not standard torchrun
# semantics. eval.py spawns one worker per visible GPU by itself.
# Here RANK/WORLD_SIZE mean node_rank/node_count, so WORLD_SIZE=1 is a
# single-node local run; total GPU workers come from CUDA_VISIBLE_DEVICES.
export CUDA_VISIBLE_DEVICES=0
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29500
export RANK=0
export WORLD_SIZE=1

# Match this to the target model used by the draft checkpoint.
target_name_or_path=Qwen/Qwen3-1.7B

# DFlash draft checkpoint shipped with the repo.
draft_name_or_path=$(realpath "$(dirname "$0")/../../dflash_ckpt/dflash_epoch_5_step_500000/dflash_epoch_5_step_500000")

# Cap each dataset to N samples for faster turnaround.
python eval.py \
    --target_name_or_path ${target_name_or_path} \
    --draft_name_or_path ${draft_name_or_path} \
    --limit-samples 50
