# Fast-RUA - Post-Training a Real-Time Robot-Use Agent

Reference notes for the RobotEra RUA Team's [paper (arXiv:2612.06021v1)](https://arxiv.org/html/2612.06021v1)
and the Fast-RUA checkout at `293c7e1`. Results are author-reported unless labeled as
local A100 runs. The paper's main backbone is Qwen3.8-27B; the later Qwen4-35B-A3B-SFT
release is not the checkpoint behind its headline results.

## Summary (copy-paste block)

```text
* Fast-RUA - Post-Training a Real-Time Robot-Use Agent
  ) Goal: TLDR - train an open-weight VLM to make fast robot decisions locally.
    Let perception tools do the 3D geometry; let the model write short Python
    calls, see what happened, and decide what to do next.
  ) Problem: frontier robot-use agents can manipulate well but are costly and
    slow. Direct simulation RL with long reasoning traces is expensive, and
    simply turning down reasoning at inference sacrifices performance.
  ) Tags: VLM, CodeAsPolicy, ActivePerception, RGBD, ClosedLoop, SFT, GRPO,
    Sim2Real, OpenWeights, LocalInference
  ) Project / videos: https://roboterax.github.io/Fast-RUA/
  ) Paper: https://arxiv.org/abs/2612.06021
  ) Code: https://github.com/roboterax/Fast-RUA - Python, Apache-2.0.
  ) Method:
    ) Data Collection: GPT-6 Astra uses the same harness in RoboDojo,
      LIBERO-PRO, RoboTwin 2.0 and RoboCasa. The paper reports 2,793 successful
      trajectories, 306 task settings and 33,932 training decisions.
    ) Data Augmentation: the main recipe mixes robot-use traces with VQA from
      FineVision and LLaVA-OneVision-1.5 to help retain visual reasoning.
    ) Preprocessing: keep successful trajectories but hide the terminal grade
      from the model; retain initial views and trim older images as needed.
    ) Training: non-thinking SFT on short plans and Python calls, with thinking-
      enabled base-model VQA targets. Sample both sources equally and normalize
      token loss per source. Then run online GRPO in LIBERO: eight rollouts per
      task and initial state, binary success reward, update on mixed outcomes.
    ) Inference: a fresh Python session per episode retains variables between
      turns. A response can chain sensing, computation and motion. The next
      turn sees requested images, values and errors.
    ) Tools: look, find, measure, goto and gripper commands. SAM3 supplies
      masks; calibrated depth or RGB-only geometry estimates object position
      and dimensions. The host handles kinematics and motion execution.
    ) Closed-loop: yes between decisions and motion chunks; sub-second model
      decisions do not imply continuous VLM control or sub-second task execution.
    ) Lower-level models: SAM3 for segmentation; no learned action head in the
      main VLM loop. The robot or simulator controller executes motion.
  ) Results: LIBERO training reaches 88.76% at update 30 (~10 h, ~650 GPU-hours).
    Held-out RoboLab-120: 20.0% base + harness, 42.1% SFT, 50.8% SFT + RL.
    RoboDojo General Pickup: 45/50 after SFT, including 36/40 unseen layouts.
    Real FR3: 35/50 vs 9/50 for base + harness, across five tasks.
  ) Pro: 3D tooling improves the base model before training; concise SFT
    improves rollout efficiency and transfer. Python calls are inspectable.
  ) Con: geometry depends on sensors and calibration. Brief reasoning can
    hinder recovery; discrete calls are not suited to high-frequency force control.
  ) Dataset / assets: released Fast-RUA-SFT-Action traces; external simulator
    assets and SAM3 weights are separate.
  ) Models: Qwen3.8-27B SFT and RL, smaller 4B/9B SFT variants, and a separate
    simulation-trained 27B-Real release. Qwen4-35B-A3B-SFT is a later release.
  ) Hardware / simulator: LIBERO, RoboLab and other simulator adapters;
    physical Franka Research 3 with Robotiq 2F-85 and RGB-D views.
```

## 1. TL;DR

Fast-RUA is a **post-trained robot-use agent**, not an end-to-end visuomotor policy.
The VLM decides what to inspect, what measurements to compute and which motion to
request. The harness turns pixels into approximate 3D measurements and checks and
executes motion through the backend. In contrast to AMP1's fixed-weight approach,
Fast-RUA changes the model weights so short, executable decisions become its default
behavior, rather than asking a generalist model to deliberate less at deployment.

## 2. Paper at a glance

| Evaluation | Reported result | What it measures |
|---|---|---|
| LIBERO (Fig. 5) | **88.76%** after 30 RL updates, about 10 hours / 650 GPU-hours | A **training-curve** point across four suites, not a held-out test score. GPT-6 Astra (80.6%) and PEAR (74.4% at convergence) are published references, not reruns. The authors estimate about 30x lower RL compute than PEAR; this excludes Fast-RUA's teacher trace collection and SFT. |
| RoboLab-120 (Fig. 4) | **20.0%** base + harness, **42.1%** SFT, **50.8%** SFT + RL | Held-out simulation benchmark. The trained checkpoints use the same 120 tasks, two seeds per task, layouts, prompts and decoding settings. On the same SFT data, 4B / 9B / 27B score 18.3% / 30.8% / 42.1%. |
| RoboDojo General Pickup (Fig. 4) | **45/50** after SFT; **36/40** on unseen layouts | In-domain task, not an unseen task family. |
| Physical Franka FR3 (Table 2) | **35/50 (70%)** vs **9/50 (18%)** for base + harness | Ten trials per task: color-matched drawers, tube sorting, marker in a cup, tree handover, and arithmetic with tiles. Whiteboard writing and Tower of Hanoi are separate qualitative demos. |
| General VQA (Table 1) | MMMU **+0.08 pp**, RealWorldQA **-2.27 pp**, ERQA **-4.25 pp** vs base | A separate VQA-co-trained **SFT** checkpoint, not a measurement of the final GRPO checkpoint. |
| Decision latency (Fig. 5) | **Below one second** per turn in the paper's setup | Time from sending observations to receiving a complete tool call. Excludes physical motion; not a latency claim for the A100 runs below. |

## 3. Architecture map

| Code | Responsibility |
|---|---|
| [`harness/src/rua_harness/runtime/episode.py`](../../harness/src/rua_harness/runtime/episode.py), [`conversation.py`](../../harness/src/rua_harness/runtime/conversation.py) | Model/tool loop, visual context, budgets and episode records |
| [`harness/src/rua_harness/kernel/`](../../harness/src/rua_harness/kernel/) | Persistent Python execution across turns and feedback capture |
| [`harness/services/sam3_server.py`](../../harness/services/sam3_server.py), [`harness/src/rua_harness/vision/`](../../harness/src/rua_harness/vision/) | Segmentation and depth or multiview geometry |
| [`harness/src/rua_harness/motion/`](../../harness/src/rua_harness/motion/), [`benches/`](../../harness/src/rua_harness/benches/), [`real/franka/`](../../harness/src/rua_harness/real/franka/) | Motion, simulator adapters and Franka backend |
| [`sft/`](../../sft/README.md), [`rl/`](../../rl/README.md) | Trajectory export, SFT + VQA, online GRPO and evaluation |
| [`serving/`](../../serving/README.md), [`examples/eval/`](../../examples/eval/README.md) | Local vLLM serving options and benchmark launchers |

## 4. Runtime, sensing and motion

1. The agent gets task text and initial camera views. It can call `robot.look` for
   fresh images, `robot.find` for masks using text or image cues, and `robot.measure`
   to estimate object geometry. RGB-D backends use depth; RGB-only backends can use
   silhouettes, triangulation or ray-plane geometry as appropriate.
2. A Python cell can reuse a prior measurement, compute a target and request motion
   with `robot.goto`. The host handles kinematics and execution. A reachable
   pose does not establish that a grasp, contact, insertion or closure will succeed.
3. Images, printed results and errors return to the model. It can remeasure, try a
   different view or change its approach. Simulator success is scored by the
   environment, not by the model's claim to have finished.

## 5. What the ablations show

- **The harness helps before training.** The authors compare a 5.4% published
  RoboLab base result with 20.0% using their harness; in LIBERO, the reported
  starting point rises from 1.6% to roughly 20%. These baselines come from PEAR.
- **Concise SFT changes behavior, not just output length.** Without SFT, direct RL
  with the harness produces long responses. Penalizing responses above 400 tokens
  shortens them but slows convergence. Direct RL reaches 45.0% on RoboLab versus
  50.8% with SFT followed by RL.
- **GRPO optimizes task completion, not verbosity.** The binary terminal reward
  gives all generated decisions in an episode the same group-relative advantage;
  observations and tool outputs are masked out of the policy loss. All-success
  initial states are sampled less often. Short responses are taught by SFT.

## 6. Local reproduction and limits

The Docker smoke run on A100s used BF16 without speculative decoding and evaluated
one Panda episode per task at seed 0. Both `Fast-RUA-27B-RL` and
`Fast-RUA-Qwen4-35B-A3B-SFT` passed 4/5. This checks the released checkpoints and
closed-loop stack, not the paper's training or latency claims.

| LIBERO task | 27B GRPO | Qwen4-35B SFT |
|---|---:|---:|
| `libero_spatial_t0`: bowl onto plate | Pass, 138 steps | Pass, 130 steps |
| `libero_object_t0`: soup into basket | Pass, 154 steps | Pass, 155 steps |
| `libero_goal_t0`: open middle drawer | Pass, 118 steps | Pass, 152 steps |
| `libero_goal_t7`: turn on stove | Pass, 92 steps | Pass, 103 steps |
| `libero_10_t9`: mug into microwave and close door | No success at 520 steps | No success at 520 steps |

Both microwave episodes reached the simulator step limit without runtime errors.
Host-side `nvidia-smi` and `ps -ef` verified GRPO on GPU 2 and Qwen4 on GPUs 0
and 3 for the articulated tasks. Run records and telemetry are on the A100 host
under `/mnt/dekel/robotics/fast-rua/runs/`. The [installation guide](../getting_started/installation.md)
and [evaluation guide](../../examples/eval/README.md) document the standard entry points.
The repo documents [`Fast-RUA-27B-Real`](../real_robot.md) separately: its SFT mixture
includes FR3-aligned simulation tasks, not physical robot demonstrations.

## 7. Reusable takeaways

- **Offload geometry, not decisions.** Keep masking and 3D estimation inspectable;
  let the model decide when to remeasure or change viewpoint after occlusion or contact.
- **Measure latency and success separately.** Record complete tool-call latency,
  simulator or controller time, and task success independently. A small single-seed
  run can surface failure modes but cannot establish an overall success rate.
- **Use feedback at motion boundaries.** Respect controller rejections and verify
  postconditions from fresh evidence. Discrete VLM turns do not replace local
  safety checks, fast feedback loops or force control.
