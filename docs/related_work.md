# Related work

| Work | What it does | What it leaves open |
|---|---|---|
| [Extended fingerprinting](https://arxiv.org/abs/1302.2028) (2013) | Finds leaked text by shared word groups, even after light rewording | Needs shared words, so a translation gets past it. No access levels |
| [RAGShield](https://arxiv.org/abs/2604.00387) (2026) | Checks uploads to a RAG system for changed numbers | Protects facts from being changed, not secrets from being leaked |
| [TriShieldRAG](https://arxiv.org/abs/2607.23838) (2026) | Screens uploads for poisoned documents | Poisoning only. No access levels |
| [When Correct Access Control Over-Delivers](https://arxiv.org/abs/2612.15633) (2026) | Finds documents whose content doesn't fit the reader's role | Works when documents are read, not when someone uploads a reworded copy |
| [Beyond Single-Agent Alignment](https://arxiv.org/abs/2604.22879) (2026) | Tracks sensitive data as it passes between AI agents | Follows data inside the system. A copy reworded outside carries no trace |
| [ChainGuard](https://doi.org/10.47852/bonviewAISC620212003) (2026) | Protects a local chatbot from prompt injection | The authors say they don't score paraphrased or translated leaks |
| [Block Means Yes](https://aivillage.org/posters/block-means-yes-extracting-protected-agent-data-through-a-guards-own/) (2026) | Shows that a chatbot guard's "blocked" replies give secrets away | Covers chatbot answers, not uploads or labels |

The idea that a refusal can reveal a secret is old. Database research described it in [1983](https://doi.org/10.1145/319830.319833) and [2005](https://doi.org/10.1145/1065167.1065183). A [survey of 118 RAG defences](https://arxiv.org/abs/2610.30193) gives a wider picture.
