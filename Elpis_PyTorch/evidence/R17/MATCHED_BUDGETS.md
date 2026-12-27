# R17 matched budgets

Parent: 475,169 native trainable parameters. Every arm has the same operation caps (16 reads, 48 events) and adds no persistent private state; reader arms use 2,048 B of scratch per engaged row. A group is parameter-matched when added parameters agree within 5%. MACs count every added matrix once: the specialist pair runs one expert per event, so its active cost is about half its listed sum, which is what `expert_narrow` matches.

| group | arm | added parameters | added MACs | training compute |
|---|---|---|---|---|
| z access (composer input) | zproj | 8,320 | 8,256 | same updates, rows and data order as the parent |
| z access (composer input) | rproj | 8,320 | 8,256 | same updates, rows and data order as the parent |
| z access (composer input) | zshuf | 8,320 | 8,256 | same updates, rows and data order as the parent |
| fixed mixers | reader_static | 36,928 | 36,672 | same updates, rows and data order as the parent |
| fixed mixers | reader_mean | 36,928 | 36,672 | same updates, rows and data order as the parent |
| fixed mixers | reader_last | 36,928 | 36,672 | same updates, rows and data order as the parent |
| fixed mixers | reader_fixed | 36,928 | 36,672 | same updates, rows and data order as the parent |
| conditional query against concatenation | reader_cond | 38,976 | 38,720 | same updates, rows and data order as the parent |
| conditional query against concatenation | reader_concat | 39,552 | 39,296 | same updates, rows and data order as the parent |
| conditional against static query (unmatched) | reader_static | 36,928 | 36,672 | same updates, rows and data order as the parent |
| conditional against static query (unmatched) | reader_cond | 38,976 | 38,720 | same updates, rows and data order as the parent |
| typed keys, static | reader_static | 36,928 | 36,672 | same updates, rows and data order as the parent |
| typed keys, static | typed_static | 37,952 | 37,696 | same updates, rows and data order as the parent |
| typed keys, conditional | reader_cond | 38,976 | 38,720 | same updates, rows and data order as the parent |
| typed keys, conditional | typed_cond | 40,000 | 39,744 | same updates, rows and data order as the parent |
| gates | reader_cond | 38,976 | 38,720 | same updates, rows and data order as the parent |
| gates | gate_none | 38,848 | 38,592 | same updates, rows and data order as the parent |
| gates | gate_constant | 38,850 | 38,592 | same updates, rows and data order as the parent |
| gates | gate_grouped | 39,360 | 39,104 | same updates, rows and data order as the parent |
| gates | gate_head | 39,360 | 39,104 | same updates, rows and data order as the parent |
| value anchor | reader_cond | 38,976 | 38,720 | same updates, rows and data order as the parent |
| value anchor | anchor_reader | 38,977 | 38,720 | same updates, rows and data order as the parent |
| value anchor | anchor_reader_nogate | 38,849 | 38,592 | same updates, rows and data order as the parent |
| attention block (unmatched) | reader_cond | 38,976 | 38,720 | same updates, rows and data order as the parent |
| attention block (unmatched) | attn_block | 63,424 | 63,424 | same updates, rows and data order as the parent |
| attention block (unmatched) | attn_noff | 44,992 | 44,992 | same updates, rows and data order as the parent |
| attention block (unmatched) | attn_onequery | 57,088 | 57,088 | same updates, rows and data order as the parent |
| attention block (unmatched) | attn_noattn | 57,024 | 57,024 | same updates, rows and data order as the parent |
| specialists, equal parameters | expert_pair | 4,386 | 4,224 | same updates, rows and data order as the parent |
| specialists, equal parameters | expert_matched | 4,192 | 4,096 | same updates, rows and data order as the parent |
| specialists, dense narrow (unmatched) | expert_pair | 4,386 | 4,224 | same updates, rows and data order as the parent |
| specialists, dense narrow (unmatched) | expert_narrow | 2,128 | 2,048 | same updates, rows and data order as the parent |
| credit and preservation | parent | 0 | 0 | same updates, rows and data order as the parent |
| credit and preservation | replay | 0 | 0 | same updates and rows, family mix differs |
| credit and preservation | preserve | 0 | 0 | extra forward passes (stored targets after each stage, one replay every fourth update) |
| credit and preservation | replay_preserve | 0 | 0 | extra forward passes (stored targets after each stage, one replay every fourth update); same updates and rows, family mix differs |
| credit and preservation | preserve_features | 0 | 0 | extra forward passes (stored targets after each stage, one replay every fourth update) |
| optimizer | parent | 0 | 0 | same updates, rows and data order as the parent |
| optimizer | normuon | 0 | 0 | SVD polar factor per matrix and step |
| optimizer | normuon_cwd | 0 | 0 | SVD polar factor per matrix and step |
