Your complete workload breaks down into **14 concrete tasks** grouped under 5 phases, updated for the 3,990-row `earbuds_working_corpus.xlsx` dataset:

### Phase 1: Data Loading & Text Preprocessing

* **Task 1 — Load & Verify the Corpus:** Load `earbuds_working_corpus.xlsx` (`earbuds_working_corpus` sheet, 3,990 rows), verify unique `review_id`s, and keep the raw `review_text` column untouched for display.
* **Task 2 — Build Condition 1 (`cleaned_text`):** Write a lightweight cleaner that lowercases English letters, normalizes whitespace/newlines, and strips emojis and copy-paste spam templates while leaving Bangla, Banglish, and English words intact.
* **Task 3 — Build Condition 2 (`converted_text`):** Build a word-level selective transliterator that converts Banglish words (e.g., `beshikkhon`, `taratari`, `nosto`, `baje`) into Bangla script while leaving pure English words untouched so English reviews aren't turned into phonetic gibberish.
* **Task 4 — Audit & Freeze Protection Rules:** Inspect a pilot sample of reviews for three edge cases:
* **Negations:** Ensure `na`, `nai`, `nei`, `noy`, and compound forms (`thake na`, `hocce na`, `uthttese na`, `chole na`) convert cleanly to Bangla without being dropped.
* **Earbuds Technical Terms & Brands:** Protect English domain words (`TWS`, `ANC`, `AirPods`, `earbuds`, `buds`, `casing`, `Type-C`, `Bluetooth`, `mic`, `bass`, `sound`, `backup`, `latency`) and brands (`Baseus`, `Xiaomi`, `DEFY`, `Apple`, `Samsung`, `Lenovo`, `Daraz`, `Motion View`).
* **Freeze:** Log 10–15 conversion errors and finalize the protection rules before touching Mubassir's test queries.



### Phase 2: Search Engine Implementation (8 Configurations)

* **Task 5 — Method 1 (Word TF-IDF Baseline):** Implement Word TF-IDF (`ngram_range=(1, 2)`, Unicode-safe `token_pattern=r'(?u)\b\w+\b'`) with cosine similarity across both `cleaned_text` and `converted_text`.
* **Task 6 — Method 2 (Character n-gram TF-IDF):** Implement Character n-gram TF-IDF (`analyzer='char_wb'`, `ngram_range=(3, 5)`) with cosine similarity across both text conditions to catch spelling variants (e.g., `chrg`/`charge`, `vlo`/`valo`).
* **Task 7 — Method 3 (TF-IDF + Truncated SVD / LSI):** Implement Truncated SVD (`random_state=42`) on the Word TF-IDF matrices with cosine similarity across both text conditions.
* **Task 8 — Method 4 (Frozen Multilingual E5 Embeddings):** Encode all 3,990 reviews (with `"passage: "` prefix) and queries (with `"query: "` prefix) using a frozen Multilingual E5 checkpoint (`intfloat/multilingual-e5-base` or `small`), cache the `.npy` embeddings, and compute cosine similarity across both text conditions.

### Phase 3: Benchmarking Export & Demo Integration

* **Task 9 — Generate & Export Ranked Results:** Run the finalized Bangla, Banglish, and English complaint queries across all 8 configurations (4 methods $\times$ 2 text conditions), measure `elapsed_time`, and export the top-10 results to a CSV with columns: `query_id`, `method`, `text_condition`, `rank`, `review_id`, `score`, and `elapsed_time`.
* **Task 10 — Save Reproducibility Config:** Document exact library versions, random seeds (`42`), SVD component count, E5 model version, and corpus row count in a config/README file.
* **Task 11 — Build Callable Search Function for Demo:** Wrap your pipeline into a clean `search_reviews(query, method, normalized, top_k=10)` function returning `review_id`, original `review_text`, processed text, `score`, and `elapsed_time` for Mubassir's Colab demo.

### Phase 4: Query Design & Human Annotation

* **Task 12 — Draft Complaint Queries:** Collaborate with Saifur and Mubassir to write wireless earbuds complaint queries (battery drain, single-bud failure, mic noise, ear pain, fake product, late delivery) in Bangla, Banglish, and English.
* **Task 13 — Label & Adjudicate Relevance Batches:** Independently label top-10 pooled reviews in **Batch A** (with Saifur) and **Batch B** (with Mubassir)—watching out for 5-star reviews that contain hidden complaints or positive contradictions—and resolve disagreements in **Batch C**.



### Phase 5: Report & Presentation

* **Task 14 — Write Methods & Present Pipeline:** Write the **Methods** section of the final report and present your preprocessing pipeline, normalization error audit, and 8 search configurations during the final presentation.