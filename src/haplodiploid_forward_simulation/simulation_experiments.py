#!/usr/bin/env python3
"""
Run a SLiM forward simulation and generate experimental plots.

Usage:
    uv run python simulation_experiments.py <slim_file> <simulation_length>

Arguments:
    slim_file:
        Name of the SLiM input file located in the project's slim/ directory.

    simulation_length:
        Number of generations to simulate.

    environment:
        The environment in which the scripts are executed: 'local' or 'server'

    experiment_name:
        name given to the simulation experiment

Example:
    uv run python simulation_experiments.py bumble_bee_forward_simulationV1.slim
    5000 local test_vcf

Output:
    Saves a figures in the figures/ directory.
"""

from figs import *
from util import *
from sys import argv
from pathlib import Path
import subprocess
import pandas as pd
import resource
import time
from sklearn.model_selection import ParameterGrid



PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


def get_config(environment, project_root):

    if environment == "local":
        slim_executable = (
            Path.home() / "alt_software_versions/SLiM.V3.7/SLiM/build/slim"
        )
        vcf_path = project_root / "data" / "test_vcf"
        labels_path = project_root / "data" / "labels"

    elif environment == "server":
        slim_executable = Path.home() / "software/slim3.7/bin/slim"
        vcf_path = project_root / "temp_data" / "test_vcf"
        labels_path = project_root / "data" / "labels"

    else:
        raise ValueError("specify 'local' or 'server' as environment at the"
                         " third command-line argument")

    return slim_executable, vcf_path, labels_path




def run_simulation(slim_file, slim_executable, vcf_path, vcf_name,
                   simulation_len, k_traj,
                   start_population_size, starting_virgin_queens,
                   max_queens_per_colony, max_colony_size, sex_ratio,
                   mean_colony_size, p_population_size_scaling,
                   p_new_queen_scaling, p_queen_success_scaling,
                   mutation_rate, recombination_rate, sd_control_queen,
                   sd_colony):
    command = [
        str(slim_executable),
        "-d", f"simulation_length={simulation_len}",
        "-d", f"K_traj={k_traj}",
        "-d", f"start_population_size={start_population_size}",
        "-d", f"starting_virgin_queens={starting_virgin_queens}",
        "-d", f"max_queens_per_colony={max_queens_per_colony}",
        "-d", f"max_colony_size={max_colony_size}",
        "-d", f"sex_ratio={sex_ratio}",
        "-d", f"mean_colony_size={mean_colony_size}",
        "-d", f"sd_colony={sd_colony}",
        "-d", f"p_population_size_scaling={p_population_size_scaling}",
        "-d", f"p_new_queen_scaling={p_new_queen_scaling}",
        "-d", f"p_queen_success_scaling={p_queen_success_scaling}",
        "-d", f"mutation_rate={mutation_rate}",
        "-d", f"recombination_rate={recombination_rate}",
        "-d", f"sd_control_queen={sd_control_queen}",
        "-d", f'vcf_path="{vcf_path}/{vcf_name}"',
        str(slim_file)
    ]
    output = subprocess.run(
        command,
        capture_output=True,
        text=True
    )
    if output.returncode != 0:
        print("SLiM ERROR:")
        print(output.stderr)
        raise RuntimeError("SLiM simulation failed")

    return output.stdout


def run_experiment(run, param_set, defaults, file,
                   exp_name, carrying_capacity, simulation_len, k_bottlenecks,
                   burn_in_time, k_bottleneck_min, slim_file, slim_executable,
                   vcf_path, labels_path):
    # merge defaults and paramset
    params = {**defaults, **param_set}

    # write param settings to file
    run_name = f"{exp_name}_{run + 1}"
    file.write(f"{run_name} : {carrying_capacity} | {params}\n")
    k_vec, k_arr = get_traj(
        simulation_len=simulation_len,
        burn_in_time=burn_in_time,
        burn_in_k=carrying_capacity,
        k_bottlenecks=k_bottlenecks,
        k_bottleneck_min=k_bottleneck_min)

    # start simulation timer and run simulation
    start = time.perf_counter()
    data = run_simulation(slim_file, slim_executable, vcf_path,
                          f'{exp_name}_{run + 1}_vcf',
                          simulation_len, k_vec, **params)

    # stop timer and write simulation time to metadata file
    stop = time.perf_counter()
    duration = stop - start
    minutes, seconds = divmod(duration, 60)
    file.write(
        f"{run_name} : run time: {int(minutes)} min {seconds:.2f} sec\n")

    # parse simulation data from stdout to dict and convert to df
    simulation_dict = (parse_to_dict(data))
    df = pd.DataFrame.from_dict(simulation_dict)

    ## add K and C trajector
    df["K"] = k_arr[:len(df)]

    # write GT labels to file
    # TODO
    labels_to_file(df, params["sd_colony"], labels_path, run, exp_name)

    # skip the first generation
    df = df[df["generation"] > 30].reset_index(drop=True)
    return df, run_name


def generate_figs(df, project_root, run_name, exp_name):
    colony_size_distribution_fig(df,
                                 project_root,exp_name,
                                 fig_name = f"{run_name}_colony_size_distribution"
                                 )

    queen_production_fig(df, project_root,
                         f"{run_name}_queen_production",
                         exp_name)
    pop_size_fig(df, project_root, f"{run_name}_population_size",
                 exp_name)

    pop_size_only_fig(df, project_root,
                      f"{run_name}_population_size_only",
                      exp_name)
    expected_heterozygosity_fig(df, project_root,
                                f"{run_name}_heterozygosity",
                                exp_name)
    k_colonies_heterozygosity_fig(
        df, project_root, f"{run_name}_k_colonies_heterozygosity",
        exp_name)

def run_experiments(exp_name, project_root, slim_file,
                    slim_executable, vcf_path, labels_path, grid,
                    defaults, simulation_len, carrying_capacity,
                    burn_in_time, k_bottlenecks, k_bottleneck_min):

    paramset_count = len(grid)
    experiment_dir = project_root / "figures" / exp_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    with open(experiment_dir / f"{exp_name}_meta_data", "w") as file:
        file.write(f"Meta data {exp_name}\n")

        for run, param_set in enumerate(grid):
            df, run_name = run_experiment(run, param_set, defaults, file,
                                          exp_name, carrying_capacity,
                                          simulation_len, k_bottlenecks,
                                          burn_in_time, k_bottleneck_min,
                                          slim_file, slim_executable, vcf_path,
                                          labels_path)

            generate_figs(df, project_root, run_name, exp_name)


            print(f"param_set {run+1} out of {paramset_count}")

def main() -> None:
    # Input parameters and path definitions
    slim_file_name = argv[1]
    simulation_len = int(argv[2])
    slim_file = PROJECT_ROOT / "slim" / slim_file_name
    environment = argv[3]


    slim_executable, vcf_path, labels_path = get_config(
        environment, PROJECT_ROOT
    )

    # burn in settings and trajectory creation
    defaults = {
        "start_population_size": 5000,
        "starting_virgin_queens": 300,
        "max_queens_per_colony": 100,
        "max_colony_size": 200,
        "sex_ratio": 0.3,
        "mean_colony_size": 50,
        "p_population_size_scaling": 1.0,
        "p_new_queen_scaling": 0.5,
        "p_queen_success_scaling": 0.8,
        "mutation_rate": 3.6e-9,
        "recombination_rate": 9e-8,
        "sd_control_queen": 50,
        "sd_colony": 30
    }

    grid = ParameterGrid({
        "p_population_size_scaling": [0.9, 1.0],
        "sd_colony": [20.0, 30.0, 40.0]
    })

    run_experiments(argv[4], PROJECT_ROOT, slim_file, slim_executable,
                    vcf_path, labels_path, grid, defaults, simulation_len,
                    carrying_capacity=500, burn_in_time=50, k_bottlenecks=2,
                    k_bottleneck_min=7000)

    # get the ram usage
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(f"Peak RAM of SLiM: {usage.ru_maxrss / 1024:.0f} MB")
if __name__ == "__main__":
    main()







