# GLIM

Code for **Breaking the Gradient Barrier: Unveiling Large Language Models for Strategic Classification**.

Xinpeng Lv, Yunxin Mao, Haoxuan Li, Ke Liang, Jinxuan Yang, Wanrong Huang, Haoang Chi, Huan Chen, Long Lan, Yuanlong Chen, Wenjing Yang, and Haotian Wang

## Experiments

- [Attention alignment](alignment/) compares attention updates with gradient descent for strategic responses and classifier updates.
- [Strategic classification](classification/) compares strategy-aware and strategy-unaware prompts on the same test samples after a linear classifier simulates strategic responses.

## Quick start

Use Python 3.10 or later. Supply the datasets separately under `data/`. See [the data loader](classification/data.py) for the expected filenames.

```bash
python -m pip install torch numpy pandas scipy scikit-learn matplotlib
python -m alignment.run --data data/diabetes_binary_health_indicators_BRFSS2015.csv
```

For classification, start a local inference server that supports chat completions and structured outputs. Adjust the port to match your server.

```bash
python -m classification.run --data-dir data --ports 8000
```

## Citation

Xinpeng Lv et al. “[Breaking the Gradient Barrier: Unveiling Large Language Models for Strategic Classification](https://proceedings.neurips.cc/paper_files/paper/2025/hash/464917b6103e074e1f9df7a2bf3bf6ba-Abstract-Conference.html).” *Advances in Neural Information Processing Systems* **38** (NeurIPS 2025), pp. 54834–54869, 2025. [DOI](https://doi.org/10.52202/085713-1644).

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{NEURIPS2025_464917b6,
  author    = {Lv, Xinpeng and Mao, Yunxin and Li, Haoxuan and Liang, Ke and
               Yang, Jinxuan and Huang, Wanrong and Chi, Haoang and Chen, Huan and
               Lan, Long and Chen, Yuanlong and Yang, Wenjing and Wang, Haotian},
  title     = {Breaking the Gradient Barrier: Unveiling Large Language Models for Strategic Classification},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2025},
  volume    = {38},
  pages     = {54834--54869},
  doi       = {10.52202/085713-1644},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2025/file/464917b6103e074e1f9df7a2bf3bf6ba-Paper-Conference.pdf}
}
```

</details>
