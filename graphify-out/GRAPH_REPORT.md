# Graph Report - F:\Codice Magistrale\Pose-Forecasting-with-Conformal-Prediction-for-Human-Robot-Interaction  (2026-04-21)

## Corpus Check
- 32 files · ~212,608 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 404 nodes · 612 edges · 17 communities detected
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 67 edges (avg confidence: 0.8)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Community 0|Community 0]]
- [[_COMMUNITY_Community 1|Community 1]]
- [[_COMMUNITY_Community 2|Community 2]]
- [[_COMMUNITY_Community 3|Community 3]]
- [[_COMMUNITY_Community 4|Community 4]]
- [[_COMMUNITY_Community 5|Community 5]]
- [[_COMMUNITY_Community 6|Community 6]]
- [[_COMMUNITY_Community 7|Community 7]]
- [[_COMMUNITY_Community 8|Community 8]]
- [[_COMMUNITY_Community 9|Community 9]]
- [[_COMMUNITY_Community 10|Community 10]]
- [[_COMMUNITY_Community 11|Community 11]]
- [[_COMMUNITY_Community 12|Community 12]]
- [[_COMMUNITY_Community 13|Community 13]]
- [[_COMMUNITY_Community 14|Community 14]]
- [[_COMMUNITY_Community 15|Community 15]]
- [[_COMMUNITY_Community 16|Community 16]]

## God Nodes (most connected - your core abstractions)
1. `crea_cilindro()` - 13 edges
2. `valuta_clip()` - 12 edges
3. `get_logger()` - 12 edges
4. `run_test_inference()` - 10 edges
5. `run_experiment()` - 9 edges
6. `Datasets` - 9 edges
7. `build_regressor()` - 8 edges
8. `_train_or_load_models()` - 8 edges
9. `flt()` - 8 edges
10. `PoseDataset` - 8 edges

## Surprising Connections (you probably didn't know these)
- `_valuta_clip_default()` --calls--> `check_collision_gt()`  [INFERRED]
  F:\Codice Magistrale\Pose-Forecasting-with-Conformal-Prediction-for-Human-Robot-Interaction\evaluate_model_default.py → F:\Codice Magistrale\Pose-Forecasting-with-Conformal-Prediction-for-Human-Robot-Interaction\evaluate_fcl.py
- `_train_or_load_models()` --calls--> `build_regressor()`  [INFERRED]
  F:\Codice Magistrale\Pose-Forecasting-with-Conformal-Prediction-for-Human-Robot-Interaction\train_regressor.py → F:\Codice Magistrale\Pose-Forecasting-with-Conformal-Prediction-for-Human-Robot-Interaction\regressor_factory.py
- `render_frame()` --calls--> `savefig()`  [INFERRED]
  F:\Codice Magistrale\Pose-Forecasting-with-Conformal-Prediction-for-Human-Robot-Interaction\visualizations\visualize_collision_cases.py → F:\Codice Magistrale\Pose-Forecasting-with-Conformal-Prediction-for-Human-Robot-Interaction\risultati\plot_results.py
- `euler_error()` --calls--> `expmap2rotmat_torch()`  [INFERRED]
  F:\Codice Magistrale\Pose-Forecasting-with-Conformal-Prediction-for-Human-Robot-Interaction\utils\loss_funcs.py → F:\Codice Magistrale\Pose-Forecasting-with-Conformal-Prediction-for-Human-Robot-Interaction\utils\data_utils.py
- `visualize()` --calls--> `expmap2xyz_torch()`  [INFERRED]
  F:\Codice Magistrale\Pose-Forecasting-with-Conformal-Prediction-for-Human-Robot-Interaction\utils\h36_ang_viz.py → F:\Codice Magistrale\Pose-Forecasting-with-Conformal-Prediction-for-Human-Robot-Interaction\utils\data_utils.py

## Communities

### Community 0 - "Community 0"
Cohesion: 0.06
Nodes (51): compute_15_distances(), compute_knn_features(), process_offline_data(), Calcola la distanza minima tra i 15 giunti umani e i link del robot.      Impl, Calcola il vettore feature (N, 38) per la ricerca KNN.      Struttura del vett, Fase 1 & 2: costruisce e salva gli artefatti offline necessari alla pipeline., Salva i risultati dell'intera grid search in un CSV nella cartella esperimento., Fase 5: valuta le collisioni umano-robot tramite FCL e scrive il report finale. (+43 more)

### Community 1 - "Community 1"
Cohesion: 0.05
Nodes (47): define_actions_cmu(), expmap2quat_torch(), expmap2rotmat(), expmap2rotmat_torch(), expmap2xyz_torch(), find_indices_256(), find_indices_srnn(), load_data_cmu() (+39 more)

### Community 2 - "Community 2"
Cohesion: 0.08
Nodes (40): _check_pure_frame(), _precompute_kinematic_pure(), evaluate_dynamic_pure.py ======================== Baseline cinematica pura: NESS, Calcola V_rel, cos_theta_full e skip_frames AABB per tutti i 25 frame.     Non u, _valuta_clip_pure(), _build_robot_objects(), check_collision_conformal_frame(), check_collision_dynamic_frame() (+32 more)

### Community 3 - "Community 3"
Cohesion: 0.08
Nodes (17): build_regressor(), LGBMQuantileWrapper, Salva il contesto di training come numpy CPU. Non tocca la VRAM., JIT-fit del backbone condiviso con il contesto di questa istanza,         poi i, Wrapper LightGBM per regressione quantile.      Usa l'objective 'quantile' di, Wrapper XGBoost per regressione quantile.      Usa l'objective 'reg:quantileer, Returns:             np.ndarray shape (n_samples,) — quantile (1-alpha) per ogn, Wrapper RealMLP (pytabkit) per regressione quantile tramite pinball loss. (+9 more)

### Community 4 - "Community 4"
Cohesion: 0.1
Nodes (32): check_dynamic4(), check_gt(), check_standard(), check_standard_frame(), compute_frame_seg_dists(), _compute_rsoft_per_seg(), _crea_cilindro(), _crea_ellissoide() (+24 more)

### Community 5 - "Community 5"
Cohesion: 0.09
Nodes (12): Datasets, get_adj_AMASS(), normalize_A(), spatio_temporal_graph(), dct_transform_numpy(), downs_from_22(), get_dct_matrix(), p_down() (+4 more)

### Community 6 - "Community 6"
Cohesion: 0.11
Nodes (21): create_pose(), update(), visualize(), define_actions(), Define the list of actions we are using.      Args       action: String with, Converts a rotation matrix to euler angles     batch pytorch version ported fro, rotmat2euler_torch(), create_pose() (+13 more)

### Community 7 - "Community 7"
Cohesion: 0.12
Nodes (10): AsymmetricConvolution, CNN_layer, ConvTemporalGraphical, depthwise_separable_conv, InteractionMask, Model, r"""The basic module for applying a graph convolution.     Args:         in_ch, Shape:         - Input[0]: Input graph sequence in :math:`(N, in_channels, T_{i (+2 more)

### Community 8 - "Community 8"
Cohesion: 0.24
Nodes (19): aggregate(), best_config_per_model(), filter_for_collision(), flt(), is_tabicl4000(), load_csv(), main(), plot_collision_vs_alpha() (+11 more)

### Community 9 - "Community 9"
Cohesion: 0.15
Nodes (8): CNN_layer, ConvTemporalGraphical, depthwise_separable_conv, Model, Shape:         - Input[0]: Input sequence in :math:`(N, in_channels,T_in, V)` f, r"""The basic module for applying a graph convolution.     Args:         in_ch, Shape:         - Input[0]: Input graph sequence in :math:`(N, in_channels, T_{i, ST_GCNN_layer

### Community 10 - "Community 10"
Cohesion: 0.13
Nodes (11): :param path_to_data:         :param actions:         :param input_n:, ang2joint(), pack(), Append zero tensors of shape [4, 3] to a batch of [4, 1] shape tensor.     Para, :param p3d0:[batch_size, joint_num, 3]     :param pose:[batch_size, joint_num,, Rodrigues' rotation formula that turns axis-angle tensor into rotation     matr, Append a [0, 0, 0, 1] tensor to a [3, 4] tensor.     Parameter:     ---------, rodrigues() (+3 more)

### Community 11 - "Community 11"
Cohesion: 0.22
Nodes (14): flt(), load_all(), main(), plot_per_tau(), plot_tau_comparison(), plot_dynamic4.py ================ Grafici per i risultati del dynamic enlargemen, One figure per tau value.     3 subplots: Precision | Recall | F1     Lines: one, 1 row × 3 columns (one per model).     Each subplot: <metric> vs target coverage (+6 more)

### Community 12 - "Community 12"
Cohesion: 0.33
Nodes (8): main(), parse_execution(), parse_fcl(), parse_folder_name(), parse_val_metrics(), extract_results.py ================== Legge tutti i risultati degli esperimenti, Extract model type and hyperparameters from experiment folder name., Returns dict with global metrics, temporal list, and physical dict.

### Community 13 - "Community 13"
Cohesion: 0.36
Nodes (1): PoseDataset

### Community 14 - "Community 14"
Cohesion: 0.4
Nodes (3): evaluate_model_default.py ========================= Calcola Precision, Recall e, Ritorna (i, gt_crash, pred_crash) dove:     - gt_crash   = check_collision_gt(ta, _valuta_clip_default()

### Community 15 - "Community 15"
Cohesion: 1.0
Nodes (1): Riferimento al backbone condiviso (singleton per device).

### Community 16 - "Community 16"
Cohesion: 1.0
Nodes (0): 

## Knowledge Gaps
- **123 isolated node(s):** `Calcola la distanza minima tra i 15 giunti umani e i link del robot.      Impl`, `Calcola il vettore feature (N, 38) per la ricerca KNN.      Struttura del vett`, `Fase 1 & 2: costruisce e salva gli artefatti offline necessari alla pipeline.`, `evaluate_dynamic_pure.py ======================== Baseline cinematica pura: NESS`, `Calcola V_rel, cos_theta_full e skip_frames AABB per tutti i 25 frame.     Non u` (+118 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `Community 15`** (1 nodes): `Riferimento al backbone condiviso (singleton per device).`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 16`** (1 nodes): `parser.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Datasets` connect `Community 6` to `Community 1`, `Community 5`?**
  _High betweenness centrality (0.043) - this node is a cross-community bridge._
- **Why does `run_fcl_evaluation()` connect `Community 0` to `Community 2`?**
  _High betweenness centrality (0.033) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `get_logger()` (e.g. with `process_offline_data()` and `_save_grid_csv()`) actually correct?**
  _`get_logger()` has 10 INFERRED edges - model-reasoned connections that need verification._
- **Are the 8 inferred relationships involving `run_test_inference()` (e.g. with `run_experiment()` and `get_logger()`) actually correct?**
  _`run_test_inference()` has 8 INFERRED edges - model-reasoned connections that need verification._
- **Are the 5 inferred relationships involving `run_experiment()` (e.g. with `setup_logging()` and `run_fcl_evaluation()`) actually correct?**
  _`run_experiment()` has 5 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Calcola la distanza minima tra i 15 giunti umani e i link del robot.      Impl`, `Calcola il vettore feature (N, 38) per la ricerca KNN.      Struttura del vett`, `Fase 1 & 2: costruisce e salva gli artefatti offline necessari alla pipeline.` to the rest of the system?**
  _123 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Community 0` be split into smaller, more focused modules?**
  _Cohesion score 0.06 - nodes in this community are weakly interconnected._