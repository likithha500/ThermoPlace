
import json
from pathlib import Path
from typing import List, Optional, Tuple

from src.qlearning.agent import QLearningPlacementAgent
from src.qlearning.trainer import TrainingConfig, QLearningTrainer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATASET_DIR = "dataset/bitbrains/fastStorage/2013-8"

# Keep this identical to the feature set used in
# your current Q-Learning experiments.
FEATURES = "cpu_ram_disk"

VM_STAGES = [50, 100, 250, 500, 750, 1000, 1250]

EPISODES_PER_STAGE = 100

BASE_OUTPUT = Path("results/progressive_training")
BASE_MODELS = Path("models/qlearning/progressive_training")


# --------------------------------------------------
# PROGRESSIVE TRAINING
# --------------------------------------------------

def find_last_valid_checkpoint(
    vm_stages: List[int],
    base_models: Path,
    feature_set: str = FEATURES,
) -> Tuple[int, Optional[QLearningPlacementAgent], Optional[Path]]:
    """Finds the latest valid v2.0+ checkpoint across progressive VM stages.

    Safely ignores missing, corrupted, or incompatible (e.g. v1.0 or mismatched
    feature_set) checkpoints.

    Returns:
        Tuple of (next_stage_index, loaded_agent_or_None, checkpoint_path_or_None).
    """
    for idx in range(len(vm_stages) - 1, -1, -1):
        max_vms = vm_stages[idx]
        ckpt_path = Path(base_models) / f"stage_{max_vms}_vms" / "q_table.json"
        if not ckpt_path.exists():
            continue
        try:
            raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if str(raw.get("version", "1.0")) == "1.0":
                continue
            agent = QLearningPlacementAgent.load_from_file(ckpt_path, feature_set=feature_set)
            return idx + 1, agent, ckpt_path
        except Exception:
            continue
    return 0, None, None


def run_progressive_training(
    dataset_dir: str = DATASET_DIR,
    features: str = FEATURES,
    vm_stages: Optional[List[int]] = None,
    episodes_per_stage: int = EPISODES_PER_STAGE,
    steps: int = 1000,
    seed: int = 42,
    base_output: Path = BASE_OUTPUT,
    base_models: Path = BASE_MODELS,
    resume: bool = True,
    save_plots: bool = True,
    verbose: bool = True,
) -> Optional[QLearningPlacementAgent]:
    """Runs progressive multi-stage Q-learning training with optional checkpoint resume."""
    stages = vm_stages if vm_stages is not None else VM_STAGES
    start_idx = 0
    agent: Optional[QLearningPlacementAgent] = None

    if resume:
        start_idx, agent, found_path = find_last_valid_checkpoint(
            stages, Path(base_models), feature_set=features
        )
        if verbose and found_path is not None:
            print(f"[*] Resuming progressive training from stage index {start_idx} ({found_path})")

    for idx in range(start_idx, len(stages)):
        max_vms = stages[idx]
        stage_name = f"stage_{max_vms}_vms"
        out_dir = Path(base_output) / stage_name
        mod_dir = Path(base_models) / stage_name
        out_dir.mkdir(parents=True, exist_ok=True)
        mod_dir.mkdir(parents=True, exist_ok=True)

        cfg = TrainingConfig(
            episodes=episodes_per_stage,
            seed=seed,
            dataset_dir=dataset_dir,
            max_vms=max_vms,
            steps=steps,
            features=features,
            output_dir=str(out_dir),
            plots_dir=str(out_dir / "plots"),
            model_path=str(mod_dir / "q_table.json"),
            overwrite=True,
            save_plots=save_plots,
            save_model=True,
        )
        trainer = QLearningTrainer(config=cfg, agent=agent)
        trainer.train(log_interval=max(1, episodes_per_stage // 5))
        agent = trainer.agent

    return agent


def main():

    agent = None

    for stage_number, max_vms in enumerate(VM_STAGES, start=1):

        print("\n" + "=" * 65)
        print(f"STAGE {stage_number}: TRAINING WITH {max_vms} VM TRACES")
        print("=" * 65)

        stage_name = f"stage_{max_vms}_vms"

        output_dir = BASE_OUTPUT / stage_name
        plots_dir = output_dir / "plots"
        model_path = BASE_MODELS / stage_name / "q_table.json"

        # Create output directories
        output_dir.mkdir(parents=True, exist_ok=True)
        plots_dir.mkdir(parents=True, exist_ok=True)
        model_path.parent.mkdir(parents=True, exist_ok=True)

        # Configure this training stage
        config = TrainingConfig(
            episodes=EPISODES_PER_STAGE,
            dataset_dir=DATASET_DIR,
            max_vms=max_vms,
            steps=100,

            features=FEATURES,

            seed=42,

            output_dir=str(output_dir),
            plots_dir=str(plots_dir),
            model_path=str(model_path),

            save_plots=True,
            save_model=True,
            overwrite=True,
        )

        # Pass the previously trained agent into
        # the next stage to preserve its Q-table
        trainer = QLearningTrainer(
            config=config,
            agent=agent
        )

        # Train the agent
        trainer.train(
            verbose=True,
            log_interval=10
        )

        # Carry the trained agent forward
        agent = trainer.agent

        print(f"\nCompleted stage with {max_vms} VM traces.")
        print(f"Q-table entries: {len(agent.q_table)}")
        print(f"Current epsilon: {agent.epsilon:.5f}")
        print(f"Model saved at: {model_path}")

    print("\n" + "=" * 65)
    print("PROGRESSIVE TRAINING COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
