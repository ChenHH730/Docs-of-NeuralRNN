:::{note} Environment requirements
Python ≥ 3.9
:::

:::::{tab-set}
::::{tab-item} pip (recommend)
```bash
pip install neuralrnn
```
::::
::::{tab-item} source code insllation (developement)
```bash
git clone https://github.com/ChenHH730/NeuralRNN.git
cd NeuralRNN
pip install -e .
```
::::
:::::

Validate installation

```python
import neuralrnn
print(neuralrnn.__version__)
```