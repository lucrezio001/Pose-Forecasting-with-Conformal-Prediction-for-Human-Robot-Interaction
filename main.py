import yaml
import os
import sys
import itertools
import time
import copy
import pickle
import gc

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Workaround: PyTorch 2.10+cu130 + PyTorch Lightning 2.6 have a compatibility bug
# in get_float32_matmul_precision() with mixed legacy/new API.
# Suppress the Lightning check that raises an error — no effect on performance.
try:
    import lightning_fabric.accelerators.cuda as _lf_cuda
    _lf_cuda._check_cuda_matmul_precision = lambda *args, **kwargs: None
except Exception:
    pass

from pipeline.data_prep import process_offline_data
from pipeline.score_extraction import process_and_save_scores
from pipeline.train_regressor import train_phase3
from pipeline.test_inference import run_test_inference
from pipeline.evaluate_fcl import run_fcl_evaluation
from pipeline.pipeline_utils import setup_logging, get_logger


def validate_config(config: dict) -> None:
    """
    Validate the configuration before launching any experiment.
    Raises SystemExit with clear messages on errors, preventing silent crashes
    after hours of training.
    """
    errors = []

    # Required top-level fields
    for key in ('experiment_mode', 'active_model', 'directories', 'model_params'):
        if key not in config:
            errors.append(f"Required key missing: '{key}'")

    if errors:
        _fail_config(errors)

    mode = config['experiment_mode']
    model = config['active_model']

    if mode not in ('single', 'batch'):
        errors.append(f"experiment_mode must be 'single' or 'batch', got: '{mode}'")
    if model not in ('xgb', 'qrf', 'tabpfn', 'tabicl', 'lgbm', 'realmlp', 'realmlp_s'):
        errors.append(f"active_model must be 'xgb', 'qrf', 'tabpfn', 'tabicl', 'lgbm', 'realmlp' or 'realmlp_s', got: '{model}'")

    col_mode = config.get('collision_tuning', {}).get('mode', 'standard')
    if col_mode not in ('standard', 'dynamic', 'dynamic2', 'dynamic3', 'dynamic4', 'dynamic4_no_conf', 'dynamic4_boost'):
        errors.append(f"collision_tuning.mode must be 'standard', 'dynamic', 'dynamic2', 'dynamic3', 'dynamic4', 'dynamic4_no_conf' or 'dynamic4_boost', got: '{col_mode}'")

    dirs = config.get('directories', {})
    for key in ('val_data', 'test_data'):
        path = dirs.get(key, '')
        if not os.path.exists(path):
            errors.append(f"Dataset file not found: directories.{key} = '{path}'")

    # In batch mode, all model parameters must be lists
    if mode == 'batch':
        batch_model_cfg = config.get('batch_run', {}).get(model, {})
        for param, val in batch_model_cfg.items():
            if not isinstance(val, list):
                errors.append(
                    f"batch_run.{model}.{param} must be a list (even with a single value), "
                    f"got: {type(val).__name__} = {val!r}"
                )
        batch_abl = config.get('batch_run', {}).get('ablation', {})
        for param, val in batch_abl.items():
            if not isinstance(val, list):
                errors.append(
                    f"batch_run.ablation.{param} must be a list, "
                    f"got: {type(val).__name__} = {val!r}"
                )

    # Alpha must be in (0, 1)
    run_key = 'batch_run' if mode == 'batch' else 'single_run'
    run_model_cfg = config.get(run_key, {}).get(model, {})
    alphas = run_model_cfg.get('alpha', [])
    if not isinstance(alphas, list):
        alphas = [alphas]
    for a in alphas:
        if not (0.0 < a < 1.0):
            errors.append(f"alpha deve essere in (0, 1), trovato: {a}")

    _fail_config(errors)


def _fail_config(errors: list) -> None:
    if errors:
        print("\n❌ CONFIGURATION ERROR (config/config.yaml):")
        for err in errors:
            print(f"   - {err}")
        print()
        sys.exit(1)

def build_exp_name(config: dict) -> str:
    """
    Build a unique experiment directory name.

    The name encodes ablation flags and model hyperparameters in compact form so
    each hyperparameter combination maps to a distinct directory.

    Ablation suffix format: _knn{0|1}_dist{0|1}_time{0|1}_pw{N}_ts{H|C}
        knn  = use_knn_matrices
        dist = use_distances
        time = use_time_feature
        pw   = past_window
        ts   = temporal_strategy ('H'=per_horizon, 'C'=constant)
    """
    active_model = config['active_model']
    abl          = config['ablation']
    run_cfg      = config['current_run']
    alpha        = run_cfg.get('alpha', 0.1)

    abl_suffix = (
        f"_knn{'1' if abl['use_knn_matrices'] else '0'}"
        f"_dist{'1' if abl['use_distances'] else '0'}"
        f"_time{'1' if abl['use_time_feature'] else '0'}"
        f"_pw{abl['past_window']}"
        f"_ts{'H' if abl['temporal_strategy'] == 'per_horizon' else 'C'}"
    )

    if active_model == 'xgb':
        return (
            f"exp_xgb_a{alpha}"
            f"_est{run_cfg['n_estimators']}"
            f"_md{run_cfg['max_depth']}"
            f"_lr{run_cfg.get('learning_rate', 0.1)}"
            f"{abl_suffix}"
        )
    elif active_model == 'qrf':
        return (
            f"exp_qrf_a{alpha}"
            f"_est{run_cfg['n_estimators']}"
            f"_md{run_cfg['max_depth']}"
            f"{abl_suffix}"
        )
    elif active_model == 'lgbm':
        return (
            f"exp_lgbm_a{alpha}"
            f"_est{run_cfg.get('n_estimators', 100)}"
            f"_nl{run_cfg.get('num_leaves', 31)}"
            f"_lr{run_cfg.get('learning_rate', 0.1)}"
            f"{abl_suffix}"
        )
    elif active_model in ('realmlp', 'realmlp_s'):
        ep = run_cfg.get('n_epochs', 64)
        ep_part = f"_ep{ep}" if ep is not None else ""
        return f"exp_{active_model}_a{alpha}{ep_part}{abl_suffix}"
    elif active_model == 'tabicl':
        ss  = run_cfg.get('subsample_size', 0)
        pb  = run_cfg.get('predict_batch_size', 0)
        ss_part = f"_ss{ss}" if ss > 0 else ""
        pb_part = f"_pb{pb}" if pb > 0 else ""
        return f"exp_tabicl_a{alpha}{ss_part}{pb_part}{abl_suffix}"
    else:
        # tabpfn and others with subsample/batch params
        ss  = run_cfg.get('subsample_size', 0)
        pb  = run_cfg.get('predict_batch_size', 0)
        ss_part = f"_ss{ss}" if ss > 0 else ""
        pb_part = f"_pb{pb}" if pb > 0 else ""
        return f"exp_{active_model}_a{alpha}{ss_part}{pb_part}{abl_suffix}"


def run_experiment(config: dict, offline_artifacts: dict, is_batch: bool = False) -> None:
    """
    Run a single complete experiment from Phase 2.5 through Phase 5.

    Phases executed:
        2.5 — Non-conformity score and covariance computation (score_extraction)
        3   — Quantile regressor training (train_regressor)
        3.5 — FCL evaluation on the validation set
        4   — Batch inference on the test set (test_inference)
        5   — FCL collision evaluation on the test set (evaluate_fcl)

    The directory name is generated by build_exp_name() and encodes the
    hyperparameter combination so separate experiments never overwrite each other.

    Args:
        config:            Runtime config with keys 'ablation', 'current_run',
                           'directories', 'active_model', 'model_params'.
        offline_artifacts: Output of process_offline_data (Phases 1–2).
        is_batch:          If True, saves under 'batch_experiments/', else 'single_experiment/'.
    """
    t_start_total = time.time()

    base_dir     = config['directories']['results_base']
    active_model = config['active_model']
    flags        = config.get('pipeline_flags', {})
    skip_test    = flags.get('skip_test_inference', False)
    collision_only = flags.get('collision_only', False)

    exp_name = build_exp_name(config)
    exp_dir  = os.path.join(base_dir, "batch_experiments" if is_batch else "single_experiment", exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    log = setup_logging(exp_dir)
    log.info("=" * 50)
    log.info(f"EXPERIMENT: {exp_name}")
    log.info("=" * 50)

    # --- COLLISION ONLY MODE: skip all phases, re-run only Phase 5 ---
    if collision_only:
        bundle_path = flags.get('test_bundle_path', '').strip()
        if not bundle_path:
            bundle_path = os.path.join(exp_dir, 'test_results.pkl')
        if not os.path.exists(bundle_path):
            raise FileNotFoundError(
                f"collision_only=true but bundle not found: '{bundle_path}'\n"
                f"Set pipeline_flags.test_bundle_path in config."
            )
        log.info(f"=== COLLISION ONLY: loading bundle from '{bundle_path}' ===")
        run_fcl_evaluation(bundle_path, config, cache_file='gt_collisions_cache.pkl')
        return

    # --- PHASE 2.5: SCORE EXTRACTION ---
    nc_scores, cov_diagonals = process_and_save_scores(offline_artifacts, config, exp_dir)

    # --- PHASE 3: TRAINING ---
    t_start_train = time.time()
    trained_models, val_results_bundle = train_phase3(config, exp_dir, offline_artifacts, nc_scores, cov_diagonals)
    t_train = time.time() - t_start_train

    # --- PHASE 3.5: FCL EVALUATION ON VALIDATION SET ---
    log.info("=== PHASE 3.5: FCL EVALUATION ON VALIDATION SET ===")
    val_bundle_path = os.path.join(exp_dir, 'val_results_bundle.pkl')
    with open(val_bundle_path, 'wb') as f:
        pickle.dump(val_results_bundle, f)

    run_fcl_evaluation(val_bundle_path, config, cache_file='VAL_gt_collisions_cache.pkl')

    # Release Windows thread resources after the grid search before starting Phase 4.
    # Prevents WinError 1450 (nonpaged pool exhaustion) on long runs.
    gc.collect()
    time.sleep(3)

    # Rename the validation FCL results file so Phase 5 does not overwrite it.
    old_txt = os.path.join(exp_dir, 'fcl_evaluation_results.txt')
    if os.path.exists(old_txt):
        os.replace(old_txt, os.path.join(exp_dir, 'VAL_fcl_evaluation_results.txt'))

    if skip_test:
        log.info("=== PIPELINE FLAGS: skip_test_inference=true → Phases 4 and 5 skipped ===")
        t_infer = 0.0
        num_test_clips = 0
        test_results_path = None
    else:
        # --- PHASE 4: TEST SET INFERENCE ---
        log.info("=== PHASE 4: TEST SET INFERENCE (PARALLEL) ===")
        t_start_infer = time.time()
        # TabPFN/TabICL models are not serialised to disk (in-context learning: too large,
        # too slow to pickle). Pass them in-memory instead.
        models_in_memory = trained_models if active_model in ('tabpfn', 'tabicl') else None
        test_results_path, num_test_clips = run_test_inference(
            config, exp_dir, offline_artifacts, models_dict=models_in_memory
        )
        t_infer = time.time() - t_start_infer

        # --- PHASE 5: FCL COLLISION EVALUATION (TEST) ---
        log.info("=== PHASE 5: FCL COLLISION EVALUATION (TEST) ===")
        run_fcl_evaluation(test_results_path, config, cache_file='gt_collisions_cache.pkl')

    t_end_total = time.time()
    t_tot = t_end_total - t_start_total
    
    # Parse FCL metrics from fcl_evaluation_results.txt to include them in the final report.
    # Parsing is coupled to the write format in evaluate_fcl.py.
    fcl_res_path = os.path.join(exp_dir, 'fcl_evaluation_results.txt')
    metrics = {}
    if os.path.exists(fcl_res_path):
        with open(fcl_res_path, 'r') as f:
            for line in f:
                if ':' in line:
                    key, val = line.strip().split(':', 1)
                    metrics[key.strip()] = val.strip()
                    
    report_path = os.path.join(exp_dir, 'execution_performance.txt')
    with open(report_path, 'w') as f:
        f.write("=== PERFORMANCE AND COLLISION REPORT ===\n")
        f.write(f"Experiment: {exp_name}\n\n")

        f.write("[FCL COLLISION METRICS]\n")
        f.write(f"TP: {metrics.get('TP', '0')} | FP: {metrics.get('FP', '0')} | FN: {metrics.get('FN', '0')} | TN: {metrics.get('TN', '0')}\n")
        f.write(f"Precision: {metrics.get('Precision', '0.0000')}\n")
        f.write(f"Recall:    {metrics.get('Recall', '0.0000')}\n")
        f.write(f"F1 Score:  {metrics.get('F1 Score', '0.0000')}\n\n")

        f.write("[EXECUTION TIMES]\n")
        f.write(f"Total Experiment Time:       {t_tot:.2f} seconds\n")
        f.write(f"Training Time (Phase 3):     {t_train:.2f} seconds\n")
        f.write(f"Inference Time (Phase 4):    {t_infer:.2f} seconds ({num_test_clips} clips)\n")
        f.write("----------------------------------------\n")

        if num_test_clips > 0:
            avg_infer_clip = (t_infer / num_test_clips) * 1000
            avg_infer_frame = avg_infer_clip / 25.0
            f.write(f"AVG INFERENCE PER CLIP:      {avg_infer_clip:.2f} ms\n")
            f.write(f"AVG INFERENCE PER FRAME:     {avg_infer_frame:.2f} ms\n")

    log.info(f"Experiment completed in {t_tot/60:.2f} minutes.")
    log.info("Final report saved to 'execution_performance.txt'")

def main() -> None:
    """
    Main entry point. Reads config/config.yaml and launches experiments in
    'single' mode (one run) or 'batch' mode (overnight grid search).

    'single' mode:
        Runs one experiment with the parameters under single_run.

    'batch' mode:
        Generates the cartesian product of ablation × model parameters and
        calls run_experiment for each combination.
        Note: every parameter in batch_run must be a list, even if it contains
        only one value (e.g. alpha: [0.9]).
    """
    log = setup_logging()
    log.info("=========================================")
    log.info("     CHICO 3D EXPERIMENT COORDINATOR     ")
    log.info("=========================================")

    with open('config/config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    validate_config(config)

    offline_dir  = os.path.join(config['directories']['results_base'], 'offline_workspace')
    val_data_path = config['directories']['val_data']
    mode         = config.get('experiment_mode', 'single')
    active_model = config.get('active_model', 'xgb')

    # Pre-compute one offline workspace per unique value of use_velocity_features.
    # In batch mode this may be [true, false] → 2 workspaces.
    # Each workspace is disk-cached; if already present it loads in under 1 s.
    if mode == 'single':
        vel_values = {config['single_run']['ablation'].get('use_velocity_features', True)}
    else:
        vel_values = set(config['batch_run']['ablation'].get('use_velocity_features', [True]))

    workspace_cache: dict[bool, dict] = {}
    for vel_flag in vel_values:
        workspace_cache[vel_flag] = process_offline_data(val_data_path, offline_dir, use_velocity_features=vel_flag)

    if mode == 'single':
        run_config = copy.deepcopy(config)
        run_config['ablation']    = config['single_run']['ablation']
        run_config['current_run'] = config['single_run'][active_model]
        vel_flag = run_config['ablation'].get('use_velocity_features', True)
        run_experiment(run_config, workspace_cache[vel_flag], is_batch=False)

    elif mode == 'batch':
        b = config['batch_run']

        abl_grid = b['ablation']
        abl_keys = list(abl_grid.keys())
        abl_vals = [abl_grid[k] for k in abl_keys]

        mod_grid = b[active_model]
        mod_keys = list(mod_grid.keys())
        mod_vals = [mod_grid[k] for k in mod_keys]

        all_keys = abl_keys + mod_keys
        all_vals = abl_vals + mod_vals
        combinazioni = list(itertools.product(*all_vals))

        log.info(f"Found {len(combinazioni)} combinations for Batch Run ({active_model.upper()}).")

        for combo in combinazioni:
            combo_dict = dict(zip(all_keys, combo))

            run_config = copy.deepcopy(config)
            run_config['ablation']    = {k: combo_dict[k] for k in abl_keys}
            run_config['current_run'] = {k: combo_dict[k] for k in mod_keys}

            vel_flag = run_config['ablation'].get('use_velocity_features', True)
            run_experiment(run_config, workspace_cache[vel_flag], is_batch=True)

if __name__ == "__main__":
    main()