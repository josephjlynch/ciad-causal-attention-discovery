# CIAD: Discovering Minimal Attention Patterns for In-Context Learning via Causal Intervention

**Course:** Machine Learning (Prof. Jie Tang)  
**Institution:** Tsinghua University  
**Date:** Fall 2025

---

## Overview

In-context learning (ICL) enables large language models to perform new tasks using only a few demonstrations, without gradient updates. While attention mechanisms are central to this capability, which specific attention patterns are causally necessary for ICL remains unclear.

We introduce **CIAD (Causal ICL Attention Discovery)**, a framework that quantifies the causal importance of different attention patterns through systematic ablation experiments. Applying CIAD to GPT-2 on the MetaICL benchmark, we discover that cross-demonstration attention is the single most important pattern for ICL, and that retaining only this pattern achieves 75% attention sparsity while maintaining approximately 95% of baseline performance. We further identify a phase transition in ICL performance at approximately 50% sparsity, exhibiting characteristics of critical phenomena from percolation theory.

---

## Key Findings

| Finding | Result |
|---------|--------|
| Most important pattern | `cross_demo` (CI = +0.101) |
| Minimal sufficient set | 1 of 4 patterns (75% sparsity) |
| Performance retention | ~95% of baseline |
| Phase transition threshold | ~50% sparsity |

See [CIAD.md](CIAD.md) for the full research paper with detailed analysis and discussion.

---

## Repository Structure

```
CIAD/
├── CIAD.ipynb              # Main notebook (self-contained)
├── CIAD.md                 # Full research paper
├── requirements.txt        # Dependencies
├── LICENSE                 # MIT License
├── .gitignore
└── README.md               # This file
```

---

## Data

**Model:** GPT-2 (125M parameters) via HuggingFace Transformers

**Dataset:** MetaICL benchmark (tweet_eval-emotion task, 4-class sentiment classification)
- 100-200 evaluation examples per condition
- 3-shot in-task demonstrations

**Validation:** BoolQ task from SuperGLUE

**Citations:**
> Min, S., et al. (2022). MetaICL: Learning to Learn In Context. *NAACL 2022*.  

---

## Methods Summary

| Step | Method | Tool |
|------|--------|------|
| Model | GPT-2 (125M parameters) | `transformers` |
| Dataset | MetaICL tweet_eval-emotion (3-shot) | `datasets` |
| Attention Extraction | Layer-wise attention weight capture | `torch` |
| Pattern Classification | 4-type taxonomy (query_to_demo, cross_demo, local_k, global) | `numpy` |
| Causal Ablation | Attention bias zeroing per pattern type | `torch` |
| Phase Transition | Sparsity sweep with sigmoid fitting | `scipy` |
| Visualization | Attention heatmaps, network graphs | `matplotlib`, `networkx` |

---

## References

1. Brown, T., et al. "Language Models are Few-Shot Learners." *NeurIPS 2020*.

2. Min, S., et al. "Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?" *EMNLP 2022*.

3. Min, S., et al. "MetaICL: Learning to Learn In Context." *NAACL 2022*.

4. Clark, K., et al. "What Does BERT Look At? An Analysis of BERT's Attention." *BlackboxNLP 2019*.

5. Olsson, C., et al. "In-context Learning and Induction Heads." *Transformer Circuits Thread, 2022*.

6. Beltagy, I., Peters, M.E., Cohan, A. "Longformer: The Long-Document Transformer." *arXiv 2020*.

7. Zaheer, M., et al. "Big Bird: Transformers for Longer Sequences." *NeurIPS 2020*.

---

## License

MIT License - see [LICENSE](LICENSE) file.

---

## Acknowledgments

Experiments were conducted on Kaggle GPU infrastructure. Model weights and datasets accessed via [HuggingFace](https://huggingface.co/).
