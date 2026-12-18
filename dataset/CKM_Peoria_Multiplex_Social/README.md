# CKM 医生网络，只保留 Peoria

来源：Coleman、Katz 与 Menzel (1966)，Burt 整理的四镇数据。四镇之间没有边，所以没有使用把 246 人合成一张图的版本。这里只保留 Peoria。数据来自 R 包 manynet 2.4.0 的 `ison_physicians$Peoria`。

117 个节点，编号 1–117。三层都是有向提名：

| layerID | 层 | 边数 |
| --- | --- | --- |
| 1 | advice，治疗问题向谁请教 | 242 |
| 2 | discussion，每周和谁讨论病例 | 154 |
| 3 | friendship，最常见面的朋友 | 147 |

边表格式是 `layerID nodeID nodeID weight`，weight 恒为 1。`CKM_Peoria_nodes.txt` 里的 adoption 是四环素采纳时间的原始编码。Bloomington、Quincy 和 Galesburg 没有并入。
