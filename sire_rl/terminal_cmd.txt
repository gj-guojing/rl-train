cd E:\code\RL-python-cpp\sire_rl
conda activate rlenv
python train.py --task_name 1128_td3_2e5_25f --step_num 100000 --frame_skip 25 --net_dim 128 128
python train.py --iseval True --task_name 1128_td3_2e5_25f --frame_skip 25 --net_dim 128 128