# NeuralRNN


**NeuralRNN is A unified framework for implementing RNN methods in cognitive neuroscience** — bringing two major paradigms under a single [Transformers](https://github.com/huggingface/transformers)-style interface:

1. **Task Optimization**([1](https://doi.org/10.1371/journal.pcbi.1004792),[2](https://doi.org/10.1016/j.neuron.2021.01.022)): Train RNNs on cognitive tasks, then reverse-engineer how they perform computation. The goal is to use RNNs as a proxy for cognitive computation.
2. **Dynamical System Reconstruction (DSR)**([3](https://doi.org/10.1038/s41583-023-00740-7),[4](https://doi.org/10.1038/s41586-025-09142-4)): Fit generative RNNs directly from neural/behavioral time series that can reproduce the dynamical properties of the target system .

Both paradigms share a unified set of model config, trainer, and analysis tools. **The only difference between the two paradigms is the Objective**: Paradigm A aims to optimize output for cognitive task performance, while Paradigm B aims to construct a dynamical system isomorphic to the target neural activity. Moreover, DSR can also be applied to reconstruct the dynamics of TBO-trained models for interpretability analysis.

![fig1](assets/fig1.jpg)

::::{grid} 3
:gutter: 3

:::{card} **🚀 Quickstarts**
:link: quickstarts/installation.md
1. Installation  
2. Quickstart
:::

:::{card} 
:header: **📖 Examples**
:link: notebook/README.md
Examples of NeuralRNN
1. Task Optimization  
2. Dynamical System Reconstruction
3. Model Usage
:::


:::{card} **🔧 API Documentation**
:link: api/reference.md
1. API
2. Tasks
3. Objectives
:::
::::