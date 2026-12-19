---
title: "MetaThink: Learning When to Think via Multi-Token Metacognitive Reasoning"
collection: publications
permalink: /publication/2026-12-17-metathink
excerpt: 'MetaThink uses a brief, multi-token self-assessment to decide when to generate a chain of thought, learning this decision through reinforcement learning without external difficulty labels.'
date: 2026-12-17
publication_year: 2027
venue: 'International Conference on Learning Representations'
paperurl: 'https://openreview.net/forum?id=XXaQpjVriy'
---
<p style="text-align:justify; text-justify:inter-ideograph;">Generating a long chain of thought (CoT) for every problem increases the computational cost of inference, even when a model can answer directly. Existing adaptive reasoning methods often rely on external difficulty labels or use a single token to select a reasoning mode. The latter can lead models to choose the same mode regardless of the problem. We propose MetaThink, a framework in which the model first generates a brief natural language assessment of the problem over multiple tokens. It then decides whether to answer directly or generate a chain of thought. During reinforcement learning, we assign a higher reward to a correct direct answer than to a correct answer obtained through CoT. This asymmetric reward enables the model to learn when additional reasoning is useful without external difficulty annotations. Experiments on mathematical reasoning tasks across multiple model sizes show that MetaThink achieves a competitive balance between accuracy and computational cost.</p>

[Download paper from here](https://openreview.net/forum?id=XXaQpjVriy)

<p style="text-align:justify; text-justify:inter-ideograph;">BibTeX formatted citation: </p>

<pre>
@inproceedings{
sun2027metathink,
title={MetaThink: Learning When to Think via Multi-Token Metacognitive Reasoning},
author={Ruopei Sun and Jianfeng Cai and Lijun Wu and Jinhua Zhu and Kangwen Zhao and Bei Wang and Mingxiao Feng and Wengang Zhou and Houqiang Li},
booktitle={The Fifteenth International Conference on Learning Representations},
year={2027},
url={https://openreview.net/forum?id=XXaQpjVriy}
}
</pre>
