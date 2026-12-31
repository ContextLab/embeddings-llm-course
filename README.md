# Assignment 3: Exploring Document Embeddings

> **Getting your repository:** GitHub will email you an invitation to your own private repository ([details below](#getting-your-repository))
>
> **Due:** February 10, 2027 at 11:59 PM EST
>
> Do your work in the notebook that's already in your repository (I recommend using Google Colab), then save it back to your repository before the deadline.

---

## Overview

**"You shall know a word by the company it keeps."** - J.R. Firth, 1957

How can a computer represent what a document is *about*? In this assignment you'll build the core of four answers to that question, from methods that count words (Deerwester et al., 1990) to a modern transformer. You'll also build three ways of turning those representations into maps. Each time, you'll compare your version with the package that people actually use, and work out how you can tell whether they match.

Then you'll put the packages to work. You'll train them on up to a million Wikipedia articles, using Hugging Face's computers, and see how often each method can match up the two halves of an article that it's never seen before.

I designed this to be about a week of work, and you'll have two weeks to do it (January 27 to February 10). That assumes you're using AI tools to help with the code. The notebook has a lot of code already written, so that you can spend your time on the parts that do the interesting work.

## Learning Objectives

By the end of this assignment, you will be able to:

- Explain how LSA, LDA, Word2Vec, and transformers turn text into numbers, and build the core of each one
- Explain what PCA, MDS, and UMAP each keep (and lose) when they draw a map
- Check your own code against a trusted version, even when the two aren't supposed to match exactly
- Test embeddings on articles that they weren't trained on
- Stream a dataset that's too big to download, and run code on somebody else's computer when yours isn't enough

---

## Dataset

We'll use the [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (6.4 million articles, from November 2023). The whole thing takes up about 11.6 GB. Instead of downloading it, you'll *stream* it, which means that you ask for one article at a time and only download what you use:

```python
from datasets import load_dataset

stream = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
for article in stream:
    print(article["title"])
    break
```

Each article is a dictionary with a `'title'`, `'text'`, `'id'`, and `'url'` (all strings).

For Parts 1 and 2, you'll use a small set of 1,500 articles, so that everything runs quickly on the free version of Colab. For Part 3, you'll use many more.

---

## Part 1: Embeddings (40 points)

For each method, I've written the code around the edges, and you'll write the part that does the real work.

| Method | What you'll write | What you'll compare it with |
|-|-|-|
| **LSA** | Find the directions that best summarize the word counts | `TruncatedSVD` (scikit-learn) |
| **LDA** | The two steps that work out the topics in each article, and the words in each topic | `LatentDirichletAllocation` (scikit-learn) |
| **Word2Vec** | The step that learns from each batch of word pairs | `Word2Vec` (gensim) |
| **MiniLM** | Attention, and the step that combines the tokens into one vector | `SentenceTransformer` (sentence-transformers) |

You won't train MiniLM yourself. Instead, you'll use the weights that its authors shared, and rebuild the calculations that use them. (You'll build and train your own transformer in Assignment 5.)

"Do they match?" means something different for each method. Some of your versions should give exactly the same numbers as the package. Others start from random numbers, so even the package won't match itself if you run it twice! For those, ask whether your version is as close to the package as the package is to itself.

### Deliverables for Part 1
- Working code for the core of all four methods, compared with the packaged versions
- Your answers to the questions after each method (they're in the notebook)
- A table that compares what the four methods do, along with your settings and your reasons for the main ones

---

## Part 2: Maps (25 points)

MiniLM represents each article using 384 numbers. To draw a map, we need to squeeze those down to two, and that means giving something up.

| Method | What you'll write | What you'll compare it with |
|-|-|-|
| **PCA** | All of it | `PCA` (scikit-learn) |
| **MDS** | The step that moves the points toward the right distances | `smacof` (scikit-learn) |
| **UMAP** | How strongly neighbors are connected, and the forces that pull points together and push them apart | `UMAP` (umap-learn) |

Then you'll look into what each one is good and bad at:

1. Measure how well each map keeps an article's *neighbors*, and how well it keeps the *distances* between articles.
2. Change something about at least two of the methods (e.g., the number of neighbors in UMAP), and see what happens.
3. Use [HyperTools](https://hypertools.readthedocs.io/) to line up your UMAP map with the packaged one, and plot them together. Then shuffle the articles in one of the maps and try it again, so that you know what a bad match looks like.
4. Choose the map that you'd show to somebody else, and label it using [DataMapPlot](https://datamapplot.readthedocs.io/). Give your groups meaningful names. "Topic 7" doesn't tell me anything!

### Deliverables for Part 2
- Working code for all three methods, compared with the packaged versions
- One figure and one table that compare all of the maps, and your experiments with the settings
- The HyperTools figure, and a labeled DataMapPlot
- A written explanation of what each method keeps and gives up. Walk me through an example, by following one article (or a small group of them) from map to map.

---

## Part 3: Matching (20 points)

If an embedding captures what an article is about, then the two halves of the same article should end up close together. That's what we'll test here.

I've written (and explained) the code that streams the articles, sets some of them aside for testing, and splits each test article into an early half and a late half. You'll write the code that:

1. **Fits** LSA, LDA, and Word2Vec to the training articles, using the packaged versions
2. **Embeds** the early and late halves separately, using the models you trained
3. **Matches** each early half with the most similar late half (using cosine similarity), and reports how often it's the right one

For your accuracy, report:
- **Accuracy@1**: how often the correct late half is the best match
- **Accuracy@5**: how often the correct late half is one of the five best matches

Why don't we test on the training articles? Because then we couldn't tell whether a method has learned something about language in general, or only about those articles.

### Running It on Hugging Face

Get everything working on a few thousand articles in Colab first. After that, you'll run the same code on up to a million articles as a Hugging Face *job*. You have a seat in our course's group, which pays for this.

1. Go to [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), and make a **Fine-grained** token. Choose **Custom**, scroll down to **Org permissions**, pick `contextlab`, and check **Start and manage Jobs in selected orgs**. That's the only box you need.
2. Run the `notebook_login()` cell in your notebook, and paste your token into the box. Never put your token in a cell! Anybody who can see your notebook could use it.
3. Start a job with 10,000 articles, to make sure that everything works. Then start one with 1,000,000.

One full run takes about 45 minutes, and costs less than 5 cents. **Please don't spend more than 50 cents in total on this assignment.** You can close your notebook while your job is running. If you do, write down the job's web address, so that you can find your results later.

### Deliverables for Part 3
- Your code, and the results from your Hugging Face job, for LSA, LDA, and Word2Vec (with at least three different numbers of training articles), plus MiniLM
- A figure that shows how each method's accuracy changes with the number of training articles. Include what you'd get by guessing at random.
- An explanation: which methods got better with more articles, which ones didn't, and why?

---

## Part 4: Essay (15 points)

Write **one short essay** (300-500 words) about what each of the four embedding methods captures about meaning, what it misses, and when you'd use it. Cover all of these, and use your own results to back up what you say:

- **Speed and data**: How long does each method take, and how much text does it need?
- **Interpretability**: Can you tell what its dimensions mean?
- **What it captures**: What does each method notice about a text, and what does it ignore?
- **Recommendations**: When would you use each one in a real application?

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
- [ ] You've built the core of all four embedding methods and all three kinds of maps, and compared each one with a packaged version
- [ ] You've answered the questions in the notebook, and explained your settings
- [ ] There's a figure and a table that compare the maps, a HyperTools figure, and a labeled DataMapPlot
- [ ] Part 3 has results from a Hugging Face job, a figure, and an explanation
- [ ] Your essay is written (300-500 words)
- [ ] Your Hugging Face token isn't anywhere in your notebook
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
2. In your full notebook, save the titles and embeddings of your articles, using one of your methods. (The "Live demo" section has code for this. The rest of the notebook takes too long to run in class.) Put the file somewhere with a public link (e.g., on the HuggingFace Hub, or on Google Drive with sharing set to "Anyone with the link").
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
| **Part 1: Embeddings** | 40 | The core of all four methods, compared with the packaged versions; clear answers and settings |
| **Part 2: Maps** | 25 | The core of all three methods; what each one keeps and gives up; readable figures |
| **Part 3: Matching** | 20 | Fitting, embedding, and matching; results from a Hugging Face job; an explanation of what more data does |
| **Part 4: Essay** | 15 | A thoughtful essay (300-500 words) that draws on your results |

**Bonus opportunities (+1 point each):**
- Exceptionally insightful analysis
- Creative additional figures (e.g., an animation, using HyperTools, of how a model changes as it trains)
- Another method, built from scratch and compared with a packaged version (e.g., GloVe or t-SNE)
- A harder matching test (e.g., more test articles, or halves that come from similar articles)

Bonus points are capped at +5 on every problem set, but since there are only four options here, the most you can earn on this one is +4.

---

## Tips for Success

### Start Small

Try each function on something tiny, where you can work out the answer by hand. (For example, what should `matching_accuracy` return if every late half is an exact copy of its early half?) Then run it on the real articles.

### When Your Version Doesn't Match

- Print the shapes. Most mistakes show up there.
- Compare one step at a time with a version that you work out by hand, using two or three articles.
- Check the sign, the order of the dimensions, and whether you subtracted the mean.
- For Word2Vec and UMAP, remember that you're not looking for a perfect match.

### Recommended Timeline

| Day | Tasks |
|-|-|
| 1-2 | Read through the notebook, and build LSA, LDA, and PCA |
| 3-4 | Build Word2Vec, MiniLM, MDS, and UMAP |
| 5 | Finish your figures, and get the matching test working in Colab |
| 6 | Run your Hugging Face job, and write your explanations and essay |
| 7 | Clean up, check that everything runs, submit |

We won't talk about transformers in class until Lecture 15 (February 8), so the notebook explains what you need for MiniLM. If you'd rather wait until after that lecture to do that part, that's fine too.

---

## Using AI

You're encouraged to use ChatGPT, Claude, or Copilot to:
- Debug errors and understand library APIs
- Generate boilerplate code
- Explain concepts from papers

You must:
- Understand all of the code you submit
- Write your own explanations, analyses, and essay, in your own words and without using AI
- Tell me what AI did, in your [AI disclaimer](#ai-disclaimer-statement)

The [syllabus](https://context-lab.com/llm-course/syllabus/) has the full AI policy, including what happens if somebody doesn't follow it.

---

## Resources

### Key Libraries
- [Sentence Transformers](https://www.sbert.net/)
- [UMAP](https://umap-learn.readthedocs.io/)
- [HyperTools](https://hypertools.readthedocs.io/)
- [DataMapPlot](https://github.com/TutteInstitute/datamapplot)
- [Gensim](https://radimrehurek.com/gensim/)
- [Scikit-learn](https://scikit-learn.org/)
- [Datasets](https://huggingface.co/docs/datasets/stream) (how streaming works)
- [Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs) (how to run code on Hugging Face)

### Papers
- Deerwester et al. (1990). [Indexing by Latent Semantic Analysis](http://wordvec.colorado.edu/papers/Deerwester_1990.pdf)
- Blei, Ng, & Jordan (2003). [Latent Dirichlet Allocation](https://www.jmlr.org/papers/v3/blei03a.html)
- Mikolov et al. (2013). [Word2Vec](https://arxiv.org/abs/1301.3781)
- Reimers & Gurevych (2019). [Sentence-BERT](https://arxiv.org/abs/1908.10084)
- McInnes et al. (2018). [UMAP](https://arxiv.org/abs/1802.03426)

---

## Questions?

Ask on our course Discord, come to office hours, or send me an email. If you get stuck, please don't wait until the last day to reach out!
