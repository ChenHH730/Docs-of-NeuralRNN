# Tutorial Notebook

These tutorials go through key features of NeuralRNN. For detailed introduction, please see [API](../api/reference.md).


| Notebook | Paradigm | Reference | Key methods |
|---|---|---|---|
| [1.ctrnn](01_ctrnn_fixedpoints_paradigmA.ipynb) | Task | Yang (2020) | `SupervisedObjective` · `find_fixed_points` |
| [2.latent circuit](02_latent_circuit_paradigmB.ipynb) | Reconstruction | Langdon & Engel (2025) | `latent_circuit` · `ReconstructionObjective` · `connection analysis` |
| [3.custom pipeline](03_custom_pipeline.ipynb) | Task | None | `CustomDataset.from_arrays` · `SupervisedObjective`|
| [4.EIRNN](04_EIRNN_paradigmA.ipynb) | Task | Song et al. (2016) | `ei_rnn` |
| [5.plrnn](05_plrnn_reconstruction_paradigmB.ipynb) | Reconstruction | Durstewitz PLRNN series | `TeacherForcingObjective` · `plrnn` · `dend_plrnn` · `alrnn` |
| [6.tiny RNN](06_tiny_RNN_paradigmB.ipynb) | Reconstruction | Ji-An et al. (2025) | `tiny_rnn` · inference |
| [7.lowrank RNN](07_lowrank_RNN_paradigmA.ipynb) | Task | Dubreuil et al. (2022) | `lowrank_rnn` · poulation structure |
| [8.lowrank RNN](08_lowrank_RNN_paradigmB.ipynb) | Reconstruction | Valente et al. (2022) | `lowrank_rnn` · LINT  |
| [9.echo_state network](09_echo_state_network_paradigmA.ipynb) | Task | Pachitariu et al., (2026) | `freeze_*` · critical init · reservoir |
| [10.constrained RNN](10_constrained_RNN_paradigmA.ipynb) | Task | seRNN; critical_init sparse/modular | `constrained_rnn` · `se_rnn` · `sparse_rnn` · `modular_rnn` · spatial regularizer  |
| [11.STP RNN](11_STP_RNN_paradigmA.ipynb) | Task | Masse et al. (2019) | STP-RNN |
| [12.multitask](12_multitask_paradigmA.ipynb) | Task | Yang et al. (2019) | multitask learning |
| [13.flexible multitask](13_flexible_multitask_paradigmA.ipynb) | Task | Driscoll et al. (2024) | dynamic motifs |
| [14.activation](14_activation_paradigmA.ipynb) | Task | Tolmachev & Engel (2025) | activation function comparison |
| [15.neural sequence](15_neural_sequence_paradigmA.ipynb) | Task | Orhan & Ma (2019); Zhou et al. (2023) Figure 3 | sequentiality index |
| [16.connectome rnn](16_connectome_rnn_paradigmB.ipynb) | Reconstruction | Beiran & Litwin-Kumar (2025) | `gain_rnn` `ReconstructionObjective` |
| [17.multi area rnn](17_multi_area_rnn_paradigmA.ipynb) | Task | Kleinman et al. (2025) | `multiarea_rnn` |
| [18.actor critic rnn](18_rl_rnn_paradigmA.ipynb) | RL | Battista et al. (2026) | `actor_critic` · `RLTrainer`|
| [19.value rnn](19_value_rnn_paradigmA.ipynb) | RL | Qian & Burrell (2024) | `gated_rnn` · `TDObjective`|

## Example notebooks
These examples implement more works with the framework of NeuralRNN. 

| Notebook | Paradigm | Reference |
|---|---|---|
| [plumetracknets](s1_plumetracknets.ipynb) | RL | Singh et al. (2023) |
| [metalearning](s2_metalearning.ipynb) | RL | Jensen et al. (2024) |
| [multi agents](s3_environment_chase.ipynb) | RL |Zhang et al. (2025) |
| [grid cell](s4_grid.ipynb) | Task | Sorscher et al. (2023) |
| [tree structure](s5_tree_structure.ipynb) | Task | Zou et al. (2023) |
| [observer experience](s6_evidence_asymmetry.ipynb) | Task | Chen et al. (2026) |
| [free recall](s7_free_recall.ipynb) | Task | Li et al. (2026) |
| [manifold and circuit](s8_manifold_and_circuit.ipynb) | Task | Pezon et al. (2026) |

