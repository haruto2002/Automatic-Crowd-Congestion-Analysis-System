# Automatic Crowd Congestion Analysis System 
![overview](figs/overview.gif)

# Overall Pipeline
<img src="figs/pipeline.png" alt="Pipeline" style="display:block; margin-bottom:30px;" />

# Crowd Risk Analysis
![demo](figs/graph.gif)
<img src="figs/heatmap.png" alt="Heatmap" />

# Setup environment

We utilize Miniconda to create the virtual environment and Python=3.10.  
The required packages are installed by executing `setup.sh`.

```bash
conda create -n <ENV_NAME> python=3.10
conda activate <ENV_NAME>

bash setup.sh
```

# Overview of Main Directories

This project contains the following main directories:

- `run`: This directory is used for managing and executing the overall pipeline.
- `run_detection`: Contains code and resources for performing person detection from video data.
- `run_tracking`: Contains code and resources for tracking detected persons across frames.

For detailed usage and instructions, please refer to the README file in each directory.


# How to Run

## demo

### Set script to run detection
```bash
python -m run_detection.set --video_root_dir demo_videos --save_root_dir demo_outputs/demo_videos --node_type rt_HF --pbs_walltime 1:00:00
```

### Run detection
```bash
bash demo_outputs/demo_videos/detection_run_info/run.sh
```

### Run tracking
```bash
python -m run_tracking.main \
hydra_log_dir=demo_outputs/demo_videos/tracking_hydra_log \
node_type=rt_HF \
result_dir=demo_outputs/demo_videos/results
```

## 202408_Yokohama_WorldPorters

### Set script to run detection
```bash
python -m run_detection.set --video_root_dir /home/aag16599bn/research/hanabi_videos/202408_Yokohama_WorldPorters --save_root_dir demo_outputs/202408_Yokohama_WorldPorters --node_type rt_HF --pbs_walltime 1:00:00
```

### Run detection
```bash
bash demo_outputs/202408_Yokohama_WorldPorters/detection_run_info/run.sh
```

### Run tracking
```bash
python -m run_tracking.main \
hydra_log_dir=demo_outputs/202408_Yokohama_WorldPorters/tracking_hydra_log \
node_type=rt_HC \
result_dir=demo_outputs/202408_Yokohama_WorldPorters/results
```