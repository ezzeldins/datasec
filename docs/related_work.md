# Related work

| Work | What it does | What it leaves open |
|---|---|---|
| [Extended fingerprinting](https://arxiv.org/abs/1302.2028) (2013) | Finds leaked text by shared word groups | Translations get past it |
| [RAGShield](https://arxiv.org/abs/2604.00387) (2026) | Checks uploads for changed numbers | Secrets being leaked |
| [TriShieldRAG](https://arxiv.org/abs/2607.23838) (2026) | Screens uploads for poisoned documents | Access levels |
| [When Correct Access Control Over-Delivers](https://arxiv.org/abs/2612.15633) (2026) | Finds documents that don't fit the reader's role | Uploads of reworded copies |
| [Beyond Single-Agent Alignment](https://arxiv.org/abs/2604.22879) (2026) | Tracks sensitive data between AI agents | Copies reworded outside the system |
| [ChainGuard](https://doi.org/10.47852/bonviewAISC620212003) (2026) | Protects a local chatbot from prompt injection | Paraphrased or translated leaks |
| [Block Means Yes](https://aivillage.org/posters/block-means-yes-extracting-protected-agent-data-through-a-guards-own/) (2026) | Shows that "blocked" replies give secrets away | Uploads and labels |

That a refusal can reveal a secret was described for databases in [1983](https://doi.org/10.1145/319830.319833) and [2005](https://doi.org/10.1145/1065167.1065183). There is also a [survey of 118 RAG defences](https://arxiv.org/abs/2610.30193).
