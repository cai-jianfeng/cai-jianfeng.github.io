---
title: "MetaThink: Learning When to Think via Multi-Token Metacognitive Reasoning"
collection: publications
state: Accepted
permalink: /publication/2026-12-17-metathink
excerpt: 'MetaThink trains reasoning models to assess a problem before choosing whether to use chain-of-thought reasoning. It learns this choice through reinforcement learning without external difficulty labels.'
date: 2026-12-17
publication_year: 2027
venue: 'International Conference on Learning Representations (ICLR)'
paperurl: 'https://openreview.net/forum?id=XXaQpjVriy'
---

Ruopei Sun, **Jianfeng Cai**, Lijun Wu, Jinhua Zhu, Kangwen Zhao, Bei Wang, Mingxiao Feng, Wengang Zhou, and Houqiang Li.

MetaThink teaches a model to decide when a problem warrants extended reasoning. The model first writes a brief assessment of the problem in natural language. It then either answers directly or works through a chain of thought. Expressing the assessment over multiple tokens gives the model room to weigh the problem before committing to a reasoning mode.

During reinforcement learning, a correct direct answer earns a higher reward than a correct answer produced with a chain of thought. This incentive lets the model learn when additional reasoning is useful without relying on external difficulty labels. On mathematical reasoning tasks, MetaThink achieves a competitive balance between accuracy and computational cost across several model sizes.

[Download PDF](https://openreview.net/pdf?id=XXaQpjVriy) · [View on OpenReview](https://openreview.net/forum?id=XXaQpjVriy)

BibTeX formatted citation

<pre>
@inproceedings{sun2027metathink,
  title     = "{MetaThink}: Learning When to Think via Multi-Token Metacognitive Reasoning",
  author    = {Ruopei Sun and Jianfeng Cai and Lijun Wu and Jinhua Zhu and Kangwen Zhao and Bei Wang and Mingxiao Feng and Wengang Zhou and Houqiang Li},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=XXaQpjVriy}
}
</pre>
