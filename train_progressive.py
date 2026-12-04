
from pathlib import Path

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
