Using reinforcement learning algorithm to train underactuated triple inverted pendulum in cpp simulator sire.
___
install:
```
conda create -n rlenv python=3.8
conda activate rlenv
pip install -r .\rl_src\requirements.txt
```
sire:

```
cd .\sire_demo\release
demo_simulation_three_part.exe
```

train:

```
conda activate rlenv
cd .\rl_src
python train.py --task TASK --task_name TASK_NAME --step_num STEP_NUM
```
eval:
```
python train.py --task TASK --task_name TASK_NAME --iseval True 
```