# Modeling data

| Local directory | Contents |
| --- | --- |
| `ltr10_evolution/raw/` | Species sequence acquisitions, Dfam references, boundary reviews, Borzoi weights and native contexts |
| `ltr10_evolution/processed/` | Versioned curation outputs, feature caches, alignments, trees and frozen pair manifests |
| `ltr10_primates/` | Earlier primate collections, orthology, sequence PCA and alignment inputs |
| `evo2/raw/` | Pinned public model weights and historical upstream source checkouts |
| `reference/`, `genome_references/`, `shared/` | Copies of the hg38 FASTA/index, HOCOMOCO kernels/annotations and atlas tables used by the interpretation analyses |
| `software/` | Local FastTree, MAFFT, IQ-TREE and historical software assets |

The CNN benchmark reads the `2026-11-16_no_alt` copy inventory, `2026-11-16_joint_tree` alignment and tips, and `2026-11-16_branch_split` pair manifests. Its trained weights are in the sibling results store.

The dataset processing recipes are versioned in [LTR10 evolution](../script/processing/ltr10_evolution), [primate collection](../script/processing/ltr10_primates) and [Evo 2 acquisition](../script/processing/evo2). The historical upstream Evo 2 and Vortex checkouts retain their own Git history under the local data store. Their revisions are `53f195997257c56c00e5ef8d33a54f5baad143a6` and `8b00afebeac745d1f31e7e2788f0e0e39fa47637`. The Evo 2 runtime dependencies are pinned in the root uv lock.
