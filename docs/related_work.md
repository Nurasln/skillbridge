# Related Work

For each source we give the reference, what it proposes, where it fits in our project, and how our use is different.

## 1. Classical retrieval: TF-IDF and BM25

### Spärck Jones (1972)
- **Title:** A Statistical Interpretation of Term Specificity and Its Application in Retrieval
- **Authors:** Karen Spärck Jones
- **Year / venue:** 1972, Journal of Documentation, 28(1), 11–21
- **Link:** https://doi.org/10.1108/eb026526

The paper says that rare words are more useful than common words when we match a query to a document. This idea became IDF. In our project, TF-IDF is one of two keyword baselines. The CV is the query and the job texts are the documents.
**How our use differs:** we use the scikit-learn version with cosine similarity, not the original formula. We only use it as a baseline to compare with the other methods.

### Robertson and Zaragoza (2009)
- **Title:** The Probabilistic Relevance Framework: BM25 and Beyond
- **Authors:** Stephen Robertson, Hugo Zaragoza
- **Year / venue:** 2009, Foundations and Trends in Information Retrieval, 3(4), 333–389
- **Link:** https://doi.org/10.1561/1500000019

This work explains the theory behind BM25. BM25 gives a score to each document based on the matching words. Repeated words help only a little, and long documents get less advantage. In our project, BM25 is the second keyword baseline.
**How our use differs:** we use the `rank-bm25` library with its default settings and we do not tune them. Our query is a whole CV, which is much longer than a normal search query.

## 2. Dense retrieval and sentence embeddings

### Reimers and Gurevych (2019)
- **Title:** Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks
- **Authors:** Nils Reimers, Iryna Gurevych
- **Year / venue:** 2019, EMNLP-IJCNLP 2019
- **Link:** https://aclanthology.org/D19-1410

Sentence-BERT turns a text into a vector. Then two texts can be compared with cosine similarity, which is fast. In our project, CVs and jobs are turned into vectors, so they can match even if they use different words for the same skill.
**How our use differs:** we do not train a model ourselves. We use a ready-made MiniLM model and a FAISS index.

### Karpukhin et al. (2020)
- **Title:** Dense Passage Retrieval for Open-Domain Question Answering
- **Authors:** Vladimir Karpukhin, Barlas Oğuz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov, Danqi Chen, Wen-tau Yih
- **Year / venue:** 2020, EMNLP 2020
- **Link:** https://doi.org/10.18653/v1/2020.emnlp-main.550

The paper shows that search with vectors can work better than BM25 on question answering. This is one reason why we use embeddings next to keyword search.
**How our use differs:** their model is trained on question and answer pairs. Our MiniLM model is ready-made and was not trained on CV and job pairs. Also, our query is a long CV, not a short question.

## 3. Hybrid search and rank fusion

### Cormack, Clarke and Büttcher (2009)
- **Title:** Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods
- **Authors:** Gordon V. Cormack, Charles L. A. Clarke, Stefan Büttcher
- **Year / venue:** 2009, SIGIR 2009, pp. 758–759
- **Link:** https://doi.org/10.1145/1571941.1572114

The paper introduces Reciprocal Rank Fusion (RRF), a simple way to merge several ranked lists into one list. The merged list is usually better than each single list. In our project, the hybrid method uses RRF to merge the vector ranking and a keyword ranking.
**How our use differs:** they merge many rankings from different search systems.Our hybrid method merges two rankings (BM25 and dense), and hybrid_fused merges three (BM25, dense and the reranker); we do not tune RRF.

## 4. Reranking

### Nogueira and Cho (2019)
- **Title:** Passage Re-ranking with BERT
- **Authors:** Rodrigo Nogueira, Kyunghyun Cho
- **Year / venue:** 2019, arXiv preprint arXiv:1901.04085
- **Link:** https://arxiv.org/abs/1901.04085

The paper uses BERT to re-sort the best results of a first search. This gave better results on the MS MARCO benchmark. Our hybrid_rerank method uses the same two-step idea.
**How our use differs:** they train a large BERT model on MS MARCO. We use bge-reranker-base, a smaller ready-made model.It can read only 512 tokens, so we shorten the CV and split each job into passages (see Dai & Callan below).

### Dai and Callan (2019)
- **Title:** Deeper Text Understanding for IR with Contextual Neural Language Modeling
- **Authors:** Zhuyun Dai, Jamie Callan
- **Year / venue:** 2019, SIGIR 2019
- **Link:** https://doi.org/10.1145/3331184.3331303

The paper uses BERT for document search. BERT can read only a limited number of tokens, so the authors split a long document into overlapping passages and score each passage. The document score is then the score of the first passage, of the best passage, or the sum of all passage scores.
**How our use differs:** we use the best-passage idea (MaxP) in our reranker: each job is split into passages that fit the 512-token limit and the job gets the score of its best passage. Unlike the paper, we do not fine-tune the model, and our query is a short summary of the CV.

## 5. CV-job matching and LLM explanations

### Ghosh and Sadaphal (2023)
- **Title:** JobRecoGPT: Explainable job recommendations using LLMs
- **Authors:** Preetam Ghosh, Vaishali Sadaphal
- **Year / venue:** 2023, arXiv preprint arXiv:2309.11805
- **Link:** https://arxiv.org/abs/2309.11805

The paper gives CVs and job descriptions to a language model. The model recommends jobs and explains why they fit. We use the same idea to write a short explanation for each ranked job.
**How our use differs:** they use GPT-4 with synthetic profiles and real IT job postings. We use Gemini and a public dataset. In our system, the LLM only explains jobs that were already ranked by the search steps. It does not choose the jobs.

## AI usage

Tool: I got help from Claude with drafting and simplifying the text, and with checking that it fits our project. I opened and checked every source myself.
