"""Recomputes ELM's human scanpath prediction (hsp) on its expected information gain map.

Up to commit bcb136ce, elm_model.py saved the posterior as the probability map, so hsp
evaluated ELM on the posterior instead of on the map it maximizes. The expected information
gain map is a deterministic function of the posterior, so the model does not need to be run
again: for each subject and image, the stored posteriors are moved to posterior_maps/ and fed
to ELMModel.next_fixation, which writes both maps exactly as a new run would. Then the
subject's hsp metrics are recomputed and the cached mean per image is deleted, so that
Metrics regenerates it (e.g. run_benchmark.py --m ELM nnIBS IVSN IRL --mts perf mm hsp).

The original json files are copied to Results/backup_elm_hsp_posterior/ before being changed.
"""
import argparse
import json
import shutil
from os import listdir, makedirs, path, remove, rename

import numpy as np
import pandas as pd

import constants as global_constants
import utils
from Metrics.scripts import human_scanpath_prediction
from Models.ELM.scripts import constants as elm_constants
from Models.ELM.scripts import loader
from Models.ELM.visualsearch.grid import Grid
from Models.ELM.visualsearch.models.elm_model import ELMModel
from Models.ELM.visualsearch.utils import utils as elm_utils
from Models.ELM.visualsearch.visibility_map import VisibilityMap


MODEL_NAME = "ELM"
BACKUP_DIR = path.join(global_constants.RESULTS_PATH, "backup_elm_hsp_posterior")
MEAN_PER_IMAGE_FILE = "human_scanpath_prediction_mean_per_image.json"


def backup_results(dataset_name, model_results_dir):
    """Copies the subjects' results, the model's mean per image, Metrics.json and Scores, only once"""
    for filename in ["Scores.json", "Scores.csv"]:
        scores_file = path.join(global_constants.RESULTS_PATH, filename)
        if path.exists(scores_file) and not path.exists(path.join(BACKUP_DIR, filename)):
            makedirs(BACKUP_DIR, exist_ok=True)
            shutil.copy2(scores_file, path.join(BACKUP_DIR, filename))

    backup_dir = path.join(BACKUP_DIR, dataset_name)
    if path.isdir(backup_dir):
        print(f"Backup already exists in {backup_dir}")
        return

    subjects_dir = path.join(model_results_dir, "subjects_predictions")
    makedirs(path.join(backup_dir, "subjects_predictions"))
    for filename in listdir(subjects_dir):
        if filename.endswith("_results.json"):
            shutil.copy2(path.join(subjects_dir, filename), path.join(backup_dir, "subjects_predictions", filename))

    mean_file = path.join(model_results_dir, MEAN_PER_IMAGE_FILE)
    if path.exists(mean_file):
        shutil.copy2(mean_file, path.join(backup_dir, MEAN_PER_IMAGE_FILE))

    metrics_file = path.join(global_constants.RESULTS_PATH, dataset_name + "_dataset", "Metrics.json")
    if path.exists(metrics_file):
        shutil.copy2(metrics_file, path.join(backup_dir, "Metrics.json"))


def migrate_image_maps(elm_model, subject_dir, image_name):
    """Moves the posteriors to posterior_maps/ and writes the expected information gain maps to probability_maps/"""
    probability_maps_dir = path.join(subject_dir, "probability_maps", image_name[:-4])
    posterior_maps_dir   = path.join(subject_dir, "posterior_maps", image_name[:-4])
    if not path.isdir(posterior_maps_dir):
        makedirs(path.dirname(posterior_maps_dir), exist_ok=True)
        rename(probability_maps_dir, posterior_maps_dir)

    number_of_maps = len(listdir(posterior_maps_dir))
    for fixation_number in range(number_of_maps):
        # round_trip parsing, so that the posterior is rewritten unchanged
        posterior_file = path.join(posterior_maps_dir, "fixation_" + str(fixation_number + 1) + ".csv")
        posterior      = pd.read_csv(posterior_file, float_precision="round_trip").to_numpy()
        elm_model.next_fixation(posterior, image_name, fixation_number, subject_dir)


def recompute_dataset(dataset_name, config_name):
    model_results_dir = path.join(global_constants.RESULTS_PATH, dataset_name + "_dataset", MODEL_NAME)
    subjects_dir      = path.join(model_results_dir, "subjects_predictions")
    backup_results(dataset_name, model_results_dir)

    dataset_info = loader.load_dataset_info(path.join(elm_constants.DATASETS_PATH, dataset_name))
    with open(path.join(elm_constants.CONFIG_DIR, config_name + ".json"), "r") as fp:
        config = json.load(fp)
    grid      = Grid(np.array(elm_constants.IMAGE_SIZE), config["cell_size"])
    elm_model = ELMModel(grid.size(), VisibilityMap(elm_constants.IMAGE_SIZE, grid, elm_constants.SIGMA), save_probability_maps=True)

    subjects = sorted(filename[:-len("_results.json")] for filename in listdir(subjects_dir) if filename.endswith("_results.json"))
    for subject in subjects:
        subject_dir     = path.join(subjects_dir, subject)
        human_scanpaths = loader.load_human_scanpaths(dataset_info["scanpaths_dir"], int(subject.split("_")[1]))
        elm_utils.rescale_scanpaths(grid, human_scanpaths)

        with open(path.join(subjects_dir, subject + "_results.json"), "r") as fp:
            subject_results = json.load(fp)
        print(f"[{dataset_name}] {subject}: {len(subject_results)} images")
        for image_name in subject_results:
            migrate_image_maps(elm_model, subject_dir, image_name)
            human_scanpath_prediction.save_scanpath_prediction_metrics(human_scanpaths[image_name], image_name, subject_dir)

    mean_file = path.join(model_results_dir, MEAN_PER_IMAGE_FILE)
    if path.exists(mean_file):
        remove(mean_file)


if __name__ == "__main__":
    available_datasets = utils.get_dirs(global_constants.DATASETS_PATH)

    parser = argparse.ArgumentParser(description="Recomputes ELM's hsp on its expected information gain map, from the stored posteriors")
    parser.add_argument("--d", "--datasets", dest="datasets", type=str, nargs="+", default=available_datasets,
                        help="Names of the datasets. Values must be in list: " + str(available_datasets))
    parser.add_argument("--c", "--config", dest="config", type=str, default=elm_constants.CONFIG_NAME,
                        help="ELM config name from Models/ELM/configs, without .json extension")
    args = parser.parse_args()

    if not all(dataset in available_datasets for dataset in args.datasets):
        raise ValueError("Invalid set of datasets")

    for dataset_name in args.datasets:
        recompute_dataset(dataset_name, args.config)
