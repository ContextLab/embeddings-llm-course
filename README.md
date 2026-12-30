# Assignment 3: Exploring Document Embeddings

> **Getting your repository:** GitHub will email you an invitation to your own private repository ([details below](#getting-your-repository))
>
> **Due:** February 10, 2027 at 11:59 PM EST
>
> Do your work in the notebook that's already in your repository (I recommend using Google Colab), then save it back to your repository before the deadline.

---

## Overview

**"You shall know a word by the company it keeps."** - J.R. Firth, 1957

How can a computer represent what a document is *about*? In this assignment you'll try out at least 10 answers to that question, from methods that count words (Deerwester et al., 1990) to modern transformers. You'll use each one to turn a set of Wikipedia articles into vectors, and then you'll draw maps of what you get. After that, you'll cut each article in half and see how often each method can match the halves back up. Finally, I'll ask you to write about what the different methods capture (and what they don't).

I designed this to be about a week of work, and you'll have two weeks to do it (January 27 to February 10). That assumes you're using AI tools to help with the code. Try to spend your time on the trade-offs between the methods, rather than on getting every last implementation detail right.

## Learning Objectives

By the end of this assignment, you will be able to:

- Explain how representations of meaning have changed, from classical methods to modern NLP
- Implement and compare several kinds of embeddings
- Make clear visualizations of high-dimensional spaces
- Evaluate embeddings quantitatively, using a document matching task
- Think critically about what each method captures (and misses) about meaning

---

## Dataset

We'll use a dataset of 250,000 Wikipedia articles. This code (which is already in your notebook) downloads and loads it:

```python
import os
import urllib.request
import pickle

# Download the dataset if it doesn't exist
dataset_url = 'https://www.dropbox.com/s/v4juxkc5v2rd0xr/wikipedia.pkl?dl=1'
dataset_path = 'wikipedia.pkl'

if not os.path.exists(dataset_path):
    print("Downloading dataset (~750MB)...")
    urllib.request.urlretrieve(dataset_url, dataset_path)
    print("Download complete.")

# Load the dataset
with open(dataset_path, 'rb') as f:
    wikipedia = pickle.load(f)

print(f"Loaded {len(wikipedia)} articles")
```

Each article is a dictionary with:
- `'title'`: Article title (string)
- `'text'`: Full article text (string)
- `'id'`: Unique identifier (string)
- `'url'`: Wikipedia URL (string)

**You don't need to use all of the articles.** I'd start with 1,000 to 5,000 while you're getting your code to work. For your final version, 5,000 to 10,000 is realistic using the free version of Colab. A smaller set is fine too, and you won't lose points for it, but please say in your notebook how many articles you used.

---

## Part 1: Implement Embedding Methods (40 points)

Implement **at least 10** embedding methods. Any 10 from the lists below will do. (The first nine have starter code in the notebook, so they're a good place to begin.) Whatever the method, you should end up with a single vector for each article in your set. Make sure you use each method the way it was designed to be used (e.g., E5 expects a prefix).

### Classical Methods

**1. Latent Semantic Analysis (LSA)**
- Use `CountVectorizer` to create a term-document matrix (raw counts, as in Deerwester et al., 1990)
- Apply `TruncatedSVD` to reduce the number of dimensions (e.g., to 300)
- Implementation: `sklearn.feature_extraction.text.CountVectorizer` + `sklearn.decomposition.TruncatedSVD`

**2. TF-IDF + SVD**
- The same idea as LSA, but with TF-IDF weights instead of raw counts
- Implementation: `sklearn.feature_extraction.text.TfidfVectorizer` + `sklearn.decomposition.TruncatedSVD`

### Static Word Embeddings (aggregate to document level)

For these three, average the vectors of the words in each article (mean pooling), and skip any words that aren't in the model's vocabulary. All three load through `gensim.downloader`.

**3. Word2Vec**
- Use the pre-trained `word2vec-google-news-300`

**4. GloVe**
- Use the pre-trained `glove-wiki-gigaword-300`

**5. FastText**
- Use the pre-trained `fasttext-wiki-news-subwords-300`
- FastText learns from pieces of words, but this version only includes vectors for whole words. That means it can't handle words it hasn't seen (you'll get a `KeyError`).

### Transformer-Based Embeddings

You can load all of these using `sentence-transformers`.

**6. Sentence-BERT (all-MiniLM-L6-v2)**
- Small and fast

**7. Sentence-BERT (all-mpnet-base-v2)**
- Higher quality than MiniLM, but slower

**8. BGE (BAAI General Embedding)**
- Try `BAAI/bge-small-en-v1.5` or `BAAI/bge-base-en-v1.5`

**9. E5**
- Designed for retrieval
- Try `intfloat/e5-small-v2` or `intfloat/e5-base-v2`
- Add the prefix `"passage: "` to each document

**10. Nomic Embed**
- An open-weights model that can handle long documents
- Try `nomic-ai/nomic-embed-text-v1.5`
- This one needs a prefix too (the [model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) lists them)

### Additional Options (pick any to reach 10+)

- **Doc2Vec**: `gensim.models.Doc2Vec` (train it on your articles)
- **Universal Sentence Encoder**: TensorFlow Hub
- **OpenAI Embeddings**: `text-embedding-3-small` (requires an API key)
- **Instructor Embeddings**: uses a different prompt for each task
- **GTR**: Google's Generalizable T5-based dense Retrievers

### Deliverables for Part 1
- Working code for each embedding method
- The settings you used for each method, along with your reasons for the main ones (write these up as text or a table, so that I don't need to go looking for them in your code)
- Your embeddings, stored in a consistent format (numpy arrays)

---

## Part 2: Visualization (25 points)

Next you'll draw maps of your embedding spaces.

### 2.1 Dimensionality Reduction with UMAP

For each embedding method:
1. Apply UMAP to reduce to 2D: `umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine')`
2. Store the 2D coordinates, so that you can use them in your plots

### 2.2 Clustering

Look for groups of related articles in two different ways:

**K-Means**
- Try several values of k (e.g., 10, 20, 50)
- Use the silhouette score to evaluate the quality of your clusters
- Implementation: `sklearn.cluster.KMeans`

**HDBSCAN**
- This finds dense regions, works out the number of clusters for you, and marks everything else as noise
- Implementation: `hdbscan.HDBSCAN`
- I suggest running HDBSCAN on your 2D UMAP coordinates. If you use the full embeddings instead, it tends to label nearly all of the articles as noise (density is hard to estimate when you have hundreds of dimensions).

### 2.3 DataMapPlot Visualizations

Use DataMapPlot to turn your coordinates and clusters into labeled maps:

```python
import datamapplot

# Create labeled visualization
fig, ax = datamapplot.create_plot(
    umap_coords,           # (n_samples, 2) array
    cluster_labels,        # Label for each point
    title="Wikipedia Embeddings",
    sub_title="Method: Sentence-BERT",
    label_wrap_width=20,
    darkmode=False
)
```

**Required visualizations:**
1. Use DataMapPlot to visualize at least **3 different embedding methods**
2. Compare K-Means and HDBSCAN clustering for the same embeddings
3. Give your clusters meaningful labels (e.g., article titles, or descriptions written by an LLM). "Cluster 7" doesn't tell me anything!

### 2.4 Comparison Visualizations

Make at least one figure that compares your methods directly. You could put DataMapPlots of different embedding methods side by side, or show how the same articles cluster differently from one method to the next.

### Deliverables for Part 2
- UMAP coordinates for all of your embedding methods
- Cluster assignments (K-Means, with several values of k, and HDBSCAN)
- At least 5 readable DataMapPlot visualizations
- A brief analysis that compares your methods to each other, and walks me through one example that shows how they differ (e.g., an article that ends up in different neighborhoods)

---

## Part 3: Document Matching Evaluation (20 points)

If an embedding captures what an article is about, then the two halves of the same article should end up close together. That's what we'll test here.

### The Task

For each document:
1. Split it into two halves (the first half and the second half of the text)
2. Embed each half separately
3. For the first half, find the most similar embedding among *all* of the second halves
4. Count it as a "match" if the second half you found came from the same document

### Implementation

```python
def evaluate_document_matching(embeddings_first_half, embeddings_second_half):
    """
    Test how well first halves can be matched to second halves.

    For each first half, rank all of the second halves by similarity, and find
    the rank of the correct one (1 = best).

    Returns accuracy@1, accuracy@5, MRR, and the array of ranks (one per document).
    """
    # Your implementation here
    pass
```

You'll need the individual ranks to make your error bars. Also, LSA and TF-IDF should be fit once and then applied to both sets of halves. (If you fit them separately, the two sets of vectors won't share the same space, so comparing them won't mean anything.)

### Metrics to Report

For each embedding method, report:
1. **Accuracy@1**: Fraction where the correct second half is the top match
2. **Accuracy@5**: Fraction where the correct second half is in the top 5 matches
3. **Mean Reciprocal Rank (MRR)**: Average of 1/rank for the correct match

### Visualization

Make a **bar plot with error bars** (or another appropriate visualization) that compares all of your embedding methods. Use bootstrap resampling to compute the confidence intervals: resample your documents (i.e., their ranks) with replacement, recompute the metric, and repeat.

### Deliverables for Part 3
- Your implementation of the document matching evaluation
- All three metrics for every method, and a bar plot comparing your methods (with error bars)
- A brief analysis: which methods performed best? Why might that be?

---

## Part 4: Reflection Essays (15 points)

Write **1-2 short essays** (300-500 words each). The first one is required, and the second is optional.

### Essay 1: Trade-offs Between Methods (Required)

Discuss all four of these trade-offs, and use some of your own results to back up what you say:
- **Speed vs. quality**: Which methods are fast, but lower quality? Which ones are slow, but excellent?
- **Interpretability**: Can you understand what the LSA dimensions (or your clusters) represent? What about the transformer embeddings?
- **What each method captures**: Do some methods pick up on topic, while others pick up on style?
- **Practical recommendations**: When would you use each method in a real application?

### Essay 2: What Is Meaning? (Optional)

If you'd like to go further, here are some questions to consider:
- What does it mean for a machine to "understand" meaning?
- Do embeddings truly capture semantics, or just statistical patterns?
- What aspects of human understanding are missing from these representations?
- How do the limitations you ran into connect to broader questions about AI and language?

You can also choose your own topic, as long as it's related to embeddings, visualization, or how we represent meaning. If you're not sure whether your topic fits, please ask me!

### Deliverables for Part 4
- 1-2 essays, in markdown cells in your notebook

---

## Submission Guidelines

### Getting Your Repository

I'll make a private repository for you for this assignment, and GitHub will email you an invitation. You'll need to accept the invitation before you can see your repository (or push anything to it). If you can't find the email, try checking your spam folder. Invitations run out after a week, so if yours stops working, please let me know and I'll send you another one.

Your repository will be called `ContextLab/embeddings-llm-course-YOUR_USERNAME`, and it starts out as a copy of [this template](https://github.com/ContextLab/embeddings-llm-course).

### Turning In Your Notebook

Your repository already has a notebook in it, called `Assignment3_Wikipedia_Embeddings.ipynb`. That's the file you'll fill in and turn in. Please keep its name (and turn in just the one notebook), so that I know which file to grade!

**If you're working in Google Colab** (this is what I'd recommend):

1. Go to your repository on GitHub and click on `Assignment3_Wikipedia_Embeddings.ipynb`. Then click the "Open in Colab" badge at the top.
2. Click **Copy to Drive** (at the top of the page). The badge opens the class template, which you can't save changes to, so do this *before* you start working.
3. Work on your copy. When you're ready to turn it in, choose **Runtime > Run all**, and make sure that everything runs without any errors.
4. Choose **File > Save a copy in GitHub**. Select your repository and the `main` branch, change the file path to `Assignment3_Wikipedia_Embeddings.ipynb` (Colab adds "Copy_of_" to the beginning), and click **OK**.

The first time you do this, Colab will ask to connect to your GitHub account. If your repository isn't in the list, open Colab's settings (the gear icon), click **GitHub**, and check "Access private repositories and organizations".

**If you're working on your own computer**, clone your repository, work on the notebook there, and then push it:

```bash
git clone https://github.com/ContextLab/embeddings-llm-course-YOUR_USERNAME.git
cd embeddings-llm-course-YOUR_USERNAME
# ...work on Assignment3_Wikipedia_Embeddings.ipynb, and save it with its outputs...
git add Assignment3_Wikipedia_Embeddings.ipynb
git commit -m "Complete Assignment 3"
git push
```

If any of this is new to you, my [GitHub tutorial](https://github.com/ContextLab/llm-course/blob/main/admin/github-tutorial.md) goes through each step.

**However you turned it in, please check that it worked.** Open your repository on [github.com](https://github.com) and click on your notebook. You should see your finished work there, including the outputs of your code. If you can't see it, then I can't either! You don't need to turn in anything on Canvas.

### Deadline

This assignment is due on **February 10, 2027 at 11:59 PM EST**. I'll grade the last version you pushed before the deadline. Problem sets lose 10 points (out of 100) for each week late, rounded up to the nearest whole week. The [syllabus](https://context-lab.com/llm-course/syllabus/) has the details. Once you get your grade back, you can also revise your work and [ask for a regrade](https://github.com/ContextLab/llm-course/blob/main/admin/github-tutorial.md#asking-for-a-regrade) (once per problem set).

### AI Disclaimer Statement

Please fill in the "AI disclaimer" section at the end of your notebook. In a few sentences, tell me what you did versus what AI did. For example: *"I designed the experiments and wrote the discussion. Claude wrote the plotting code, which I tested and edited. I have reviewed everything in this submission."* If you didn't use AI, just say so. If you worked with anybody else, please list their names here too.

### Notebook Requirements

Your notebook should run from start to finish in Google Colab with a GPU runtime. That includes the code for downloading the data and installing any libraries you need. Use markdown headings that match the parts of the assignment.

I won't re-run your code for this one. Instead, the AI graders and I will look at whatever is saved in your notebook, so **please make sure that all of your outputs are there when you submit**. Figures need to be saved as ordinary pictures (e.g., from matplotlib, or DataMapPlot's static plots). An interactive figure (e.g., from plotly) won't show up unless you also save a static copy.

### Before You Submit

- [ ] The notebook runs from start to finish without errors, and all of its outputs (including the figures) are saved
- [ ] You've said how many articles you used
- [ ] At least 10 embedding methods work, and you've explained your settings
- [ ] There are at least 5 DataMapPlot visualizations, with a written comparison
- [ ] The document matching results include all three metrics, a bar plot with error bars, and an analysis
- [ ] Essay 1 is written
- [ ] The code is commented and organized
- [ ] The "Live demo" section works
- [ ] The AI disclaimer is filled in

---

## Presenting Your Work (50 points)

You'll present this assignment during the X-hour on **Thursday, February 11 (12:15–1:05)**. That's the day after this assignment is due, so please set up your demo before then. You'll have about 10 minutes:

1. **Run your embeddings live** (about 3 minutes, 10 points). Type in a few words, and show us which articles are closest, using the "Live demo" section of your notebook. Please also share a link, so that the whole class can try their own searches.
2. **Walk us through part of your code** (about 5 minutes, 25 points). I'll choose the part at random, and you'll find out what it is when it's your turn. Everyone will get a different part. You'll put your notebook on the screen, and tell us what the idea is, how *your* code carries it out, what you tested, and how we can see that it works. You can run your code and draw on the whiteboard, but you won't be able to use notes or AI. Have your full notebook open and already run before class starts (the copy that you share for the demo won't have everything in it).
3. **Answer questions** from me and your classmates (about 2 minutes, 15 points).

The best way to prepare is to make sure that you understand how *all* of your notebook works. Try explaining each part out loud, without looking at your code!

### Sharing Your Demo

Your repository is private, so your classmates can't open it. To make a link that they can use:

1. In Colab, choose **File > Save a copy in Drive**.
2. In your full notebook, save the titles and embeddings of about 1,000 articles, using one of your methods. (The "Live demo" section has code for this. The full dataset and all 10 methods take too long to load in class.) Put the file somewhere with a public link (e.g., on the HuggingFace Hub, or on Google Drive with sharing set to "Anyone with the link").
3. In the copy, delete everything except the "Live demo" section. It should have its own imports, and it should load your file from its public link.
4. Uncomment the last line of the demo.
5. Click **Share**, change "Restricted" to "Anyone with the link", and copy the link.
6. Open the link in a private browser window to make sure that it opens. Then run the whole copy in a fresh session. It should be ready to use in less than 2 minutes.
7. Post your link on Discord on the day of the session, before 12:15.

If your notebook is late, or if you can't make it to the session, you'll present to me during an office hour within 1 week of the X-hour. The [syllabus](https://context-lab.com/llm-course/syllabus/) has the details.

---

## Grading Rubric (100 points)

If you meet all of the requirements, you'll earn a solid "B." To move into (potential) "A" territory, you'll need to go above and beyond, or go especially deep into one or more parts of the assignment. If you're not sure what that might look like, please ask me!

Your notebook is scored out of 100 points, using the categories below. That score counts for 50 of the 100 points for this assignment, and your presentation is worth the other 50. For example, if you earn 90 points for your notebook and 43 for your presentation, your grade would be 0.5 × 90 + 43 = 88. Bonus points only count if you earn at least 20 of the 25 walkthrough points.

| Component | Points | Criteria |
|-|-|-|
| **Part 1: Embeddings** | 40 | At least 10 methods implemented correctly; settings reported, with reasons for the main ones |
| **Part 2: Visualization** | 25 | UMAP, both kinds of clustering, at least 5 readable DataMapPlots, and a comparison of your methods |
| **Part 3: Evaluation** | 20 | Document matching for every method, a bar plot with error bars, and an analysis |
| **Part 4: Essays** | 15 | A thoughtful essay about trade-offs (300-500 words) that draws on your results |

**Bonus opportunities (+1 point each):**
- Exceptionally insightful analysis
- Creative additional visualizations
- Thorough comparison of clustering methods

Bonus points are capped at +5 on every problem set, but since there are only three options here, the most you can earn on this one is +3. (Writing the second essay doesn't earn you a bonus on its own.)

---

## Tips for Success

### Start Small

Get everything working on a small set of articles, all the way through to the bar plot, before you scale up. Save your embeddings to a file (e.g., using `np.save`) so that you don't need to recompute them every time you restart. The `.gitignore` file in your repository tells git to skip the dataset and any `.pkl`, `.npy`, or `.npz` files, since GitHub won't accept files over 100 MB.

### Computational Efficiency
- Use a GPU runtime in Colab for the transformer models
- Process your documents in batches
- For large models, consider using `float16` precision

### Running Out of Memory

Free Colab gives you around 12 GB of memory, and the word vectors alone can use up several of those (Word2Vec takes about 3.6 GB once it's loaded). When you're done with something big, delete it:

```python
import gc
del w2v_model  # also try wikipedia_full, once you've chosen your articles
gc.collect()
```

You'll need the word vectors again in Part 3. You can either load them a second time (they'll already be downloaded), or embed the halves of your articles at the same time as the full articles.

### Recommended Timeline

| Day | Tasks |
|-|-|
| 1-2 | Set up your environment, implement 5+ embedding methods |
| 3-4 | Finish your embeddings, create your visualizations |
| 5 | Implement the document matching evaluation |
| 6 | Run your final experiments, write your essay(s) |
| 7 | Clean up, check that everything runs, submit |

### Using GenAI Effectively

You're encouraged to use ChatGPT, Claude, or Copilot to:
- Debug errors and understand library APIs
- Generate boilerplate code
- Explain concepts from papers

You must:
- Understand all of the code you submit
- Write your own analysis and essays
- Tell me what AI did, in your [AI disclaimer](#ai-disclaimer-statement)

---

## Resources

### Key Libraries
- [Sentence Transformers](https://www.sbert.net/)
- [UMAP](https://umap-learn.readthedocs.io/)
- [HDBSCAN](https://hdbscan.readthedocs.io/)
- [DataMapPlot](https://github.com/TutteInstitute/datamapplot)
- [Gensim](https://radimrehurek.com/gensim/)
- [Scikit-learn](https://scikit-learn.org/)

### Papers
- Deerwester et al. (1990). [Indexing by Latent Semantic Analysis](http://wordvec.colorado.edu/papers/Deerwester_1990.pdf)
- Mikolov et al. (2013). [Word2Vec](https://arxiv.org/abs/1301.3781)
- Reimers & Gurevych (2019). [Sentence-BERT](https://arxiv.org/abs/1908.10084)
- McInnes et al. (2018). [UMAP](https://arxiv.org/abs/1802.03426)

---

## Questions?

Ask on our course Discord, come to office hours, or send me an email. If you get stuck, please don't wait until the last day to reach out!
