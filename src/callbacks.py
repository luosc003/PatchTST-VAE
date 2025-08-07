import csv
from pathlib import Path
import logging
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class MetricsLoggerCallback(BaseCallback):
    """
    A custom callback that logs key training metrics to a CSV file.
    """

    def __init__(self, log_path: Path, verbose=0):
        super().__init__(verbose)
        self.log_path = log_path
        self.csv_file = None
        self.csv_writer = None
        self.headers = [
            "time/total_timesteps",
            "rollout/ep_rew_mean",
            "rollout/ep_len_mean",
            "info/improvement",
            "info/mse_final",
            "info/stability_penalty",
            "info/action_value",
            "train/loss",
            "train/approx_kl",
            "train/clip_fraction",
            "train/entropy_loss",
            "train/explained_variance",
            "train/policy_gradient_loss",
            "train/value_loss",
            "train/std",
        ]

    def _on_training_start(self) -> None:
        """Called at the start of training."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_file = open(self.log_path, "w", newline="")
        self.csv_writer = csv.DictWriter(
            self.csv_file, fieldnames=self.headers, extrasaction="ignore"
        )
        self.csv_writer.writeheader()
        logging.info(f"Metrics logging started. Data will be saved to {self.log_path}")

    def _on_step(self) -> bool:
        """Called at each step, logs data to the CSV."""
        if self.logger.name_to_value:
            log_data = {"time/total_timestesteps": self.num_timesteps}

            for key in self.headers:
                if key in self.logger.name_to_value:
                    log_data[key] = self.logger.name_to_value[key]

            if self.model.ep_info_buffer:
                infos = [ep_info for ep_info in self.model.ep_info_buffer]
                if infos:
                    for key in self.headers:
                        if key.startswith("info/"):
                            info_key = key.split("/")[1]
                            if info_key in infos[0]:
                                log_data[key] = np.mean(
                                    [info[info_key] for info in infos]
                                )

            self.csv_writer.writerow(log_data)
        return True

    def _on_training_end(self) -> None:
        """Called at the end of training."""
        if self.csv_file:
            self.csv_file.close()
        logging.info("Metrics logging finished.")
