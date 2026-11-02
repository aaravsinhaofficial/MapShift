# MapShift: Controlled Post-Intervention Evaluation for Embodied World Models

## Citation

```bibtex
@inproceedings{sinha2026mapshift,
  author    = {Sinha, Aarav},
  title     = {{MapShift}: Controlled Post-Intervention Evaluation for Embodied World Models},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://neurips.cc/virtual/2026/loc/sydney/poster/139852}
}
```

[Camera-ready paper (PDF)](paper.pdf), [Conference page](https://neurips.cc/virtual/2026/loc/sydney/poster/139852)

MapShift, our evaluation protocol, asks a simple question: is it possible for an agent to find a detour, when a familiar passage to it closes? In MapShift, we let an agent explore without reward, then face planning, inference, or adaptation tasks, but only after one property of the world changes. Furthermore, each edited world is paired with its unchanged counterpart, allowing us to (through controlled post-intervention evaluation (CPE)) test changes in distance, connectivity, movement dynamics, or the meaning of cues.

## Selected results

**MapShift-2D (Figure 3).** Across eight held-out layouts, updating the map scored 0.102 higher than reusing it when the world stayed the same. The gap grew to **0.304** when routes changed and **0.724** when cue meanings changed.

![Figure 3. Planning ranks under the two protocols and the score advantage of updating the map on held-out layouts.](docs/figures/protocol-comparison.png)

**ProcTHOR (Figure 4).** Across 371 held-out houses, local updating and reusing the old map had nearly identical navigation success when the target stayed put. After it moved, success was **64.1%** with local updating and **10.9%** with the old map, a paired gain of 53.2 percentage points (95% CI 50.1 to 56.2).

With the learned model and planner held fixed, the system that wrote observations directly into its map led by 4.1 percentage points in unchanged houses. After relocation, the system that reconstructed its map from recurrent state led by 22.4 points.

![Figure 4. Target relocation increases the benefit of local map updates and reverses the ranking of two ways to build the learned model’s planning map.](docs/figures/procthor-target-relocation.png)

The code is licensed under [MIT](LICENSE) and generated benchmark outputs under [CC BY 4.0](THIRD_PARTY_LICENSES.md).
