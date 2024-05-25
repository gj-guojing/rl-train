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
python train.py --task TASK --TASK_NAME --step STEP
```
eval:
```
python train.py --eval TASK_NAME
```