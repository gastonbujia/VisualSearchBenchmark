import argparse
from os import path

import Metrics.main as metrics_module
import constants as global_constants
import utils
from Models.ELM import main as elm_module
from Models.ELM.scripts import constants as elm_constants


MODEL_NAME = "ELM"


def run_elm_dataset(dataset_name, config_name, human_subject, number_of_processes, save_probability_maps):
    elm_module.setup_and_run(
        dataset_name,
        config_name=config_name,
        image_name=None,
        image_range=None,
        human_subject=human_subject,
        number_of_processes=number_of_processes,
        save_probability_maps=save_probability_maps,
    )


def main(
    datasets,
    config_name=elm_constants.CONFIG_NAME,
    metrics=None,
    force_execution=False,
    human_subject=None,
    number_of_processes=elm_constants.NUMBER_OF_PROCESSES,
    save_probability_maps=False,
):
    for dataset_name in datasets:
        model_results_dir = path.join(
            global_constants.RESULTS_PATH, dataset_name + "_dataset", MODEL_NAME
        )
        if force_execution:
            if path.isdir(model_results_dir):
                utils.delete_precomputed_results(dataset_name, MODEL_NAME)

        if human_subject is None and utils.found_precomputed_results(dataset_name, MODEL_NAME):
            print(f"Found precomputed results for {MODEL_NAME} on {dataset_name} dataset")
            continue

        print(f"Running {MODEL_NAME} on {dataset_name} dataset")
        run_elm_dataset(
            dataset_name,
            config_name,
            human_subject,
            number_of_processes,
            save_probability_maps,
        )

    if metrics:
        cum_perf = "perf" in metrics
        multimatch = "mm" in metrics
        human_scanpath_prediction = "hsp" in metrics

        metrics_module.main(
            datasets,
            [MODEL_NAME],
            cum_perf,
            multimatch,
            human_scanpath_prediction,
            plot_results=False,
        )


if __name__ == "__main__":
    available_datasets = utils.get_dirs(global_constants.DATASETS_PATH)
    available_metrics = global_constants.AVAILABLE_METRICS

    parser = argparse.ArgumentParser(
        description="Run ELM on specific datasets and optionally compute benchmark metrics"
    )
    parser.add_argument(
        "--d",
        "--datasets",
        dest="datasets",
        type=str,
        nargs="+",
        default=available_datasets,
        help="Names of the datasets on which to run ELM. Values must be in list: "
        + str(available_datasets),
    )
    parser.add_argument(
        "--c",
        "--config",
        dest="config",
        type=str,
        default=elm_constants.CONFIG_NAME,
        help="ELM config name from Models/ELM/configs, without .json extension",
    )
    parser.add_argument(
        "--mts",
        "--metrics",
        dest="metrics",
        type=str,
        nargs="*",
        default=[],
        help="Names of the metrics to compute. Values must be in list: "
        + str(available_metrics)
        + ". Leave blank to not run any.",
    )
    parser.add_argument(
        "--f",
        "--force",
        dest="force",
        action="store_true",
        help="Deletes ELM precomputed results and forces execution.",
    )
    parser.add_argument(
        "--human-subject",
        type=int,
        default=None,
        help="Use a human subject's scanpaths as ELM fixations, mainly for HSP internals.",
    )
    parser.add_argument(
        "--proc",
        type=str,
        default=elm_constants.NUMBER_OF_PROCESSES,
        help="Number of processes to use, or 'all'.",
    )
    parser.add_argument(
        "--save-probability-maps",
        action="store_true",
        help="Save probability maps during ELM execution.",
    )

    args = parser.parse_args()

    invalid_datasets = not all(dataset in available_datasets for dataset in args.datasets)
    invalid_metrics = not all(metric in available_metrics for metric in args.metrics)
    if invalid_datasets or invalid_metrics:
        raise ValueError("Invalid set of datasets or metrics")

    main(
        args.datasets,
        config_name=args.config,
        metrics=args.metrics,
        force_execution=args.force,
        human_subject=args.human_subject,
        number_of_processes=args.proc,
        save_probability_maps=args.save_probability_maps,
    )
