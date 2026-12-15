---
license: apache-2.0
language:
- en
multilinguality:
- monolingual
configs:
- config_name: default
  data_files:
  - split: train
    path: "train/*.scenic"
  - split: test
    path: "test/*.scenic"
---

# Scenic Driving Scenario Dataset

## Overview

a dataset of 105 pairs of [Scenic 2.0](https://link.springer.com/article/10.1007/s10994-021-06120-5) programs with their scenario description in natural language (English). Based on the original [32 example scenarios](https://github.com/BerkeleyLearnVerify/Scenic/tree/main/examples). The dataset pas produced part of the [paper](https://arxiv.org/abs/2410.09829) with the following [codebase](https://github.com/assistive-autonomy/scenic-driving-scenarios)


## Loading the dataset

```python
# ensure that datasets==3.6.0 is installed
from datasets import load_dataset
dataset = load_dataset("assistive-autonomy/scenic-driving-scenarios", trust_remote_code=True)['train']
```

## Citation

```
@inproceedings{rubavicius2025conversationalcodegenerationcase,
title = {Conversational Code Generation: a Case Study of Designing a Dialogue System for Generating Driving Scenarios for Testing Autonomous Vehicles},
author = {Rimvydas Rubavicius and Antonio Valerio Miceli-Barone and Alex Lascarides and Subramanian Ramamoorthy},
url = {https://arxiv.org/abs/2410.09829},
year = {2025},
date = {2025-09-08},
booktitle = {Proceedings of GeCoIn 2025: Generative Code Intelligence Workshop, co-located with the 28th European Conference on Artificial Intelligence
(ECAI-2025)
}
```
