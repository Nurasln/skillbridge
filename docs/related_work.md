Related Work
1. Classical retrieval: TF-IDF and BM25

Papers: Spärck Jones (1972); Robertson & Zaragoza (2009)

Spärck Jones (1972) proposed that rare words should count more than common words when matching a query to a document. This idea became IDF. Robertson and Zaragoza (2009) describe BM25, which builds on the same idea and also handles repeated words and document length. For us, TF-IDF and BM25 are the simple keyword baselines: the CV is the query and the job texts are the documents.

2. Dense retrieval and sentence embeddings

Papers: Reimers & Gurevych (2019); Karpukhin et al. (2020)

Sentence-BERT (Reimers and Gurevych, 2019) turns a text into a vector, so two texts can be compared with cosine similarity. Karpukhin et al. (2020) show that searching with such vectors can find better results than BM25 on question answering. This matters for us because a CV and a job can fit together even if they use different words for the same skill.

3. Hybrid search and rank fusion (RRF)

Papers: Cormack, Clarke & Büttcher (2009)

Cormack et al. (2009) propose Reciprocal Rank Fusion (RRF), a simple way to merge several ranked lists into one. Their results show that the merged list is usually better than each single list. In our project, the hybrid method uses this idea to combine the keyword ranking and the embedding ranking.

4. Reranking

Papers: Nogueira & Cho (2019)

Nogueira and Cho (2019) use BERT to re-sort the best candidates from a first search step, and this improved the results on the MS MARCO benchmark. The point is that a slower and stronger model only has to look at a few candidates. Our hybrid_rerank method follows the same two-step idea.

5. CV-job matching and LLM explanations

Papers: Ghosh & Sadaphal (2023)

JobRecoGPT (Ghosh and Sadaphal, 2023) gives CVs and job descriptions to a language model, which recommends jobs and explains why they fit. We use a similar idea to write short explanations for the jobs our system ranks.

References
Robertson, S. & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 3(4), 333–389. https://doi.org/10.1561/1500000019
Reimers, N. & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP 2019. https://aclanthology.org/D19-1410
Karpukhin, V. et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. EMNLP 2020. https://doi.org/10.18653/v1/2020.emnlp-main.550
Cormack, G. V., Clarke, C. L. A. & Büttcher, S. (2009). Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods. SIGIR 2009, 758–759. https://doi.org/10.1145/1571941.1572114
Nogueira, R. & Cho, K. (2019). Passage Re-ranking with BERT. arXiv:1901.04085. https://arxiv.org/abs/1901.04085
Spärck Jones, K. (1972). A Statistical Interpretation of Term Specificity and Its Application in Retrieval. Journal of Documentation, 28(1), 11–21. https://doi.org/10.1108/eb026526
Ghosh, P. & Sadaphal, V. (2023). JobRecoGPT: Explainable job recommendations using LLMs. arXiv:2309.11805. https://arxiv.org/abs/2309.11805

AI usage
I received help while drafting the sections.
