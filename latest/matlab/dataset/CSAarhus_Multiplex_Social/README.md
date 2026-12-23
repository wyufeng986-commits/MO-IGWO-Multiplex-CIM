# CS-Aarhus Multiplex Social (3-layer paper subset)

**Source (real):** Magnani, Micenkova & Rossi, *Combinatorial Analysis of Multiple Networks*, arXiv:1303.4986 (2013).  
Computer Science department social multiplex at Aarhus University.

**Original layers (5):** lunch, facebook, coauthor, leisure, work.  
**Paper subset (3):** `lunch`, `facebook`, `work` — the three densest non-coauthor layers.  
Dropped: `coauthor` (only 21 edges), `leisure` (weaker than lunch/work).

| | |
|--|--|
| N | 61 |
| L | 3 |
| Undirected edges | lunch 193 / facebook 124 / work 194 |

Rebuild:

```matlab
cd('matlab')
build_csaarhus_social_adj
```

Raw files: `dataset/CS-Aarhus_Multiplex_Social/Dataset/`.
