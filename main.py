import argparse
import sys
from pathlib import Path
import logging

# Ensure the project root is in the Python path
project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.utils import setup_logging
from src.data_generator import generate_grid_data
from src.train_predictor import train_predictor
from src.train_reflector import train_reflector
from src.inference import run_inference


def main():
    """Main execution pipeline for the research project."""
    logger = setup_logging()
    parser = argparse.ArgumentParser(
        description="A research pipeline for power grid reflective prediction adjustment."
    )
    parser.add_argument(
        "--generate-data", action="store_true", help="Run the data generation step."
    )
    parser.add_argument(
        "--train-predictor",
        action="store_true",
        help="Run the predictor training step.",
    )
    parser.add_argument(
        "--train-reflector",
        action="store_true",
        help="Run the reflector training step.",
    )
    parser.add_argument(
        "--run-inference",
        action="store_true",
        help="Run the inference and visualization step.",
    )
    parser.add_argument(
        "--all", action="store_true", help="Run all steps from scratch."
    )
    args = parser.parse_args()

    if args.all:
        run_gen = run_pred_train = run_refl_train = run_inf = True
    else:
        run_gen = args.generate_data
        run_pred_train = args.train_predictor
        run_refl_train = args.train_reflector
        run_inf = args.run_inference

    if not any([run_gen, run_pred_train, run_refl_train, run_inf]):
        logger.info("No task selected. Use --all or specific flags like --train-predictor to run a task.")
        parser.print_help()
        return

    if run_gen:
        logger.info("===== TASK: Data Generation =====")
        generate_grid_data()

    if run_pred_train:
        logger.info("===== TASK: Predictor Training =====")
        train_predictor()

    if run_refl_train:
        logger.info("===== TASK: Reflector Training =====")
        train_reflector()

    if run_inf:
        logger.info("===== TASK: Inference & Visualization =====")
        run_inference()

    logger.info("Pipeline execution finished.")

if __name__ == "__main__":
    main()