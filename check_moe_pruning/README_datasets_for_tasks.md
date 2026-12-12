# Task

context: Large Language Model based on Mixture of Experts
task: to remove unused or not necessary experts based on human/prompt languages used (only two, Italian and English) and tasks to do
question: 

1. which datasets to use to evaluate the experts usage based on human/prompt language
2. which dataset to use to evaluate the experts usage based on tasks
3. create a list of possible tasks and for each task a list of datasets to use

which datasets to use to specialize the model for Java programming language for applications in the area of the Graph Theory and Heuristic Optimization

# Answer

I'll check the current Italian benchmarks and Java code datasets, then build the list.

Here's a practical dataset plan. It is organised around how expert pruning in an MoE actually works. You run calibration data through the model, record which experts the router picks (activation frequency and total gate weight, per layer), and prune the experts that are rarely used. Then you check the pruned model on benchmarks it never saw during calibration.

Two recent findings shape the plan:

- **A small calibration set is enough.** In the EASY-EP work, the experts a domain needs could be identified reliably using only a handful of demonstrations.
- **Calibration data is more forgiving than expected.** A 2026 robustness study found that pruning quality doesn't necessarily increase as we increase calibration set size, cross-lingual calibration can remain competitive in the regime that matters for deployment, and pretraining-like public calibration data can be a strong proxy for task-specific or private data.

So you need three kinds of data: calibration sets (a few hundred to a few thousand samples each), "negative" sets for things you want to remove, and separate held-out benchmarks to check what the pruning broke.

------

## 1. Datasets for expert usage by human language (Italian + English)

**Parallel corpora.** These matter most, because the same content appears in both languages. Routing differences then come from the language, not the topic.

- **FLORES-200** (eng_Latn / ita_Latn). Also useful as a negative set, since it has the same sentences in about 200 languages. Experts that fire mainly on languages you'll never use are candidates for pruning.
- **Belebele** (the same reading-comprehension questions in 122 languages, including ita/eng)
- **Europarl, OPUS** (EN–IT pairs)
- **Global-MMLU or MMLU-ProX** (Italian subsets), for parallel knowledge questions

**Monolingual, pretraining-like calibration data:**

- English: **FineWeb**, **C4**, **WikiText**
- Italian: **FineWeb-2 (ita_Latn)**, **CulturaX (it)**, Italian Wikipedia

**Native-Italian evaluation (after pruning):**

- **Evalita-LLM**: all tasks are native Italian, avoiding issues of translating from Italian and potential cultural biases. It is entirely implemented in LM Evaluation Harness, so it plugs straight into a standard eval pipeline.
- **CALAMITA**: a rolling benchmark, enabling continuous integration of new tasks and models, described by its authors as the broadest Italian benchmark so far.
- **ITA-Bench** (SapienzaNLP, on Hugging Face): including tasks originally developed in Evalita and adapted to LLMs.

**English evaluation:** MMLU, ARC, HellaSwag, IFEval and similar.

**Tip:** language and task interact. Run your task calibration sets (section 2) in both English and Italian, translated if necessary. Otherwise you may prune experts that handle "Italian + code" or "Italian + math".

## 2. Datasets for expert usage by task

Use a mixed calibration set with one block per task. Record routing statistics separately for each block, then take the union of the experts you need to keep. Keep a general-text block such as FineWeb as a baseline, so you don't prune experts that every task shares.

If your tasks are narrow, the EASY-EP approach works well: take a few dozen examples from the target domain, let the original model generate responses, and use those as the calibration set. The paper builds its set by sampling a small number of task demonstrations from a specific domain and generating responses with the original model.

## 3. Tasks and datasets

| Task                            | Calibration / evaluation (EN)             | Italian counterpart                                          |
| ------------------------------- | ----------------------------------------- | ------------------------------------------------------------ |
| General knowledge and reasoning | MMLU, MMLU-Pro, ARC, HellaSwag, BBH       | Global-MMLU-it, ITA-Bench (ARC-it, HellaSwag-it), Evalita-LLM |
| Math                            | GSM8K, MATH, MGSM                         | MGSM has no Italian, so translate GSM8K; check CALAMITA math tasks |
| Code generation                 | HumanEval, MBPP, MultiPL-E, LiveCodeBench | Translate prompts into Italian                               |
| Code understanding / repair     | CodeXGLUE, Defects4J, CodeSearchNet       | Italian prompts over the same code                           |
| Instruction following / chat    | IFEval, Alpaca, UltraChat, OpenAssistant  | Italian translations of Alpaca / UltraChat, CALAMITA generative tasks |
| Summarisation                   | CNN/DailyMail, XSum                       | Evalita-LLM summarisation, WikiLingua (it)                   |
| Translation EN↔IT               | FLORES-200, WMT                           | same, both directions                                        |
| QA / RAG                        | SQuAD, Natural Questions, TriviaQA        | SQuAD-it, Belebele-ita                                       |
| Classification / sentiment      | SST-2, MNLI                               | Evalita (SENTIPOLC, hate speech, NLI tasks)                  |
| NER / information extraction    | CoNLL-2003                                | Evalita NER, WikiNEuRal-it                                   |
| Tool use / function calling     | BFCL, xLAM function-calling               | Translate prompts                                            |
| Safety / refusals               | XSTest, HarmBench, AdvBench prompts       | Translate prompts. Keep this block so you don't prune away safety behaviour. |

## 4. Specialising for Java, graph theory and heuristic optimisation

**a) Large Java corpora (continued pretraining or calibration):**

- **The Stack v2, Java subset**. It is derived from the Software Heritage archive and covers 600+ languages.
- **Stack-Edu (Java)**, a quality-filtered version. In the SmolLM2 ablations, Java performed better with threshold 2 (a looser filter than the default for other languages).
- **Domain filter:** keep only files that import or mention graph and optimisation libraries: **JGraphT**, Guava `graph`, JUNG, **Timefold/OptaPlanner**, **jMetal**, **MOEA Framework**, **Jenetics**, **ECJ**, **Choco Solver**, OR-Tools Java. This filtered slice is your best domain corpus.

**b) Problem → solution pairs in Java (fine-tuning on graph algorithms):**

- **Project CodeNet**: around 14 million code samples, each representing a solution to one of nearly 4,000 coding problems, with Java among its main languages.
- **CodeContests** and **xCodeEval**: both include Java solutions and Codeforces tags such as *graphs*, *shortest paths*, *dfs and similar*, *flows*, *trees* and *dsu*. Filter by those tags.
- **Instruction data** such as Magicoder OSS-Instruct or OpenCodeInstruct, filtered to Java and graph/optimisation keywords.
- **Rosetta Code** (Java), for classic algorithms like Dijkstra, Kruskal, TSP and graph colouring.

**c) Graph reasoning (natural language, convertible to "implement this in Java"):**

- NLGraph, GraphInstruct, GraphArena

**d) Heuristic optimisation (instances and LLM-for-heuristics benchmarks):**

- Instance libraries for testing generated heuristics: **TSPLIB**, **CVRPLIB**, **OR-Library**, **QAPLIB**, **DIMACS** (colouring, clique), **SNAP** graphs, MaxSAT competition instances
- LLM-designed heuristics: **FunSearch**, **EoH**, **ReEvo**, **HeuriGym**, **CO-Bench**
- Modelling problems from text: **NL4Opt**, **OptiBench**

These are mostly Python-based. Port the task templates to Java, and use the instance libraries as a test harness: the code must compile, run, and produce a solution whose quality is close to the best known.

**e) Evaluation:**

- **MultiPL-E Java** and **HumanEval-X Java** for general Java skill
- **Defects4J** for repair
- A **held-out set of graph and optimisation problems** from CodeNet or CodeContests, scored by test pass rate and by solution quality relative to the best known

**Two practical notes:**

1. Include Italian-language prompts for the Java tasks (e.g. "Implementa in Java l'algoritmo di Dijkstra…"), so the experts used for Italian prompts plus Java code survive pruning.
2. Do the pruning first, then fine-tune on the Java domain data. Fine-tuning helps the remaining experts recover what was lost.

I checked the Italian benchmarks, the pruning papers and the main code corpora against current sources. The names in sections 3 and 4c–d (specific benchmarks, instruction datasets and instance libraries) are from my own knowledge and weren't checked here. Before using them, confirm their licences and whether they have Italian or Java versions. If it helps, I can turn this into a doc with links and suggested calibration-set sizes.



# Task

How to replace an expert?
Are the following possibilities applicable?

1. to reuse an expert with a smaller score but used very often. The difference of score must be less than a predefined threshold
2. delete the expert
3. replace the expert with a "low-rank matrix factorization" representation
4. merge 2 or more experts. How to merge 2 or more experts?

# Answer

Yes, all four work, and all four are used in the MoE compression literature. Whichever you choose, you have to handle two things: the expert's weights, and the router, which still sends tokens to the old expert.

## Background: what "replacing" means

In an MoE layer, the router computes logits $g = W_r h$, takes the top-k, and outputs $y=\sum_{i\in \text{top-}k} p_i E_i(h)$. Any replacement has to say what happens to tokens that would have gone to the removed expert $E_j$:

- **Drop it from routing:** delete row $j$ of $W_r$ so the router picks the next-best expert.
- **Redirect:** send expert $j$'s slot to another expert $E_m$.
- **Keep the slot, cheaper expert:** leave the routing alone and put a cheaper module in slot $j$.

After any of these, a short "healing" step makes a big difference: either a light fine-tune or LoRA, or distillation from the original model on your Italian/English calibration data.

------

## 1. Reuse a similar, heavily used expert (redirect)

**Applicable**, with one change to the criterion. Don't compare router *scores*, because two experts can have similar scores but compute different functions. Compare **what the experts output** on the same tokens.

- On calibration data, compute the expert outputs $E_a(h)$ and $E_b(h)$ for the same hidden states $h$.
- Similarity: the mean cosine similarity of those outputs, or the relative error $\|E_a(h)-E_b(h)\|/\|E_a(h)\|$.
- If the similarity is above (or the error below) your threshold, delete $E_a$ and point its router row at $E_b$. When a token's top-k now contains $E_b$ twice, add the two gate weights together.

Routing similarity is a useful extra signal: the correlation of the two router logit columns, or how often both experts land in the top-k together. Experts that are often co-selected are good candidates.

**Pros:** no new parameters, nothing to train, and you can undo it.
 **Cons:** the chosen expert now carries more load, and tokens that relied on what was unique to $E_a$ lose it.

## 2. Delete the expert

**Applicable**, and it's the simplest option. Remove the expert's weights and its row in $W_r$. The top-k then picks the next expert, with the softmax renormalised over the experts that remain.

There are three ways to choose which experts to delete:

- **Frequency or total gate weight** (cheap, but can be misleading)
- **Output-aware scores** (gate weight × expert output norm; EASY-EP uses this idea)
- **Reconstruction loss**: prune the subset that changes the layer output least. NAEE ("Not All Experts are Equal") does this by enumeration.

Delete a **different number of experts in each layer**. Usually some layers are far more redundant than others. It also helps to lower top-k slightly in redundant layers.

## 3. Replace with a low-rank factorisation

**Applicable.** Each expert's FFN matrices (gate, up and down projections) become $W \approx U V^\top$ with rank $r \ll d$.

Plain truncated SVD on each expert loses a lot of accuracy, because expert weights are usually not low-rank. Three variants work better:

- **Activation-aware SVD:** whiten using calibration activations before the SVD (the ASVD / SVD-LLM approach). This keeps the directions your data actually uses.
- **Shared base plus low-rank deltas:** $W_i \approx W_{\text{base}} + U_iV_i^\top$, where $W_{\text{base}}$ is the frequency-weighted mean of all the experts. Experts in the same layer share a lot of structure, so the deltas compress much better than the full matrices. D²-MoE and Sub-MoE take this approach.
- **Mixed treatment:** keep important experts at full rank, make middling ones low-rank, and delete or redirect rarely used ones.

The cheapest replacement of all is a constant vector: replace an expert with its mean output on the calibration data. MoNE calls this a "novice". It works surprisingly well for rarely used experts.

## 4. Merge two or more experts

**Applicable.** MC-SMoE ("Merge, then Compress") and HC-SMoE are the reference methods. The steps:

**a) Group the experts.** Cluster the experts in each layer by output similarity, router-logit similarity or weight similarity. Use hierarchical clustering, or a "dominant expert" approach: the most-used experts become cluster centres, and the others join the closest one.

**b) Align the neurons before averaging. Without this step, merging fails.** An FFN expert is permutation-invariant: you can reorder its hidden neurons (rows of W_gate and W_up, columns of W_down) without changing what it computes. Two experts trained separately have their neurons in different orders, so averaging them as they are mixes unrelated neurons. To align them:

- find a permutation $P$ that matches each neuron in expert B to a neuron in expert A, using weight similarity or activation correlation on calibration data, solved with the Hungarian algorithm (the "weight matching" idea from Git Re-Basin);
- apply $P$ to B: $W_{\text{up}}^B \leftarrow P W_{\text{up}}^B$, $W_{\text{gate}}^B \leftarrow P W_{\text{gate}}^B$, $W_{\text{down}}^B \leftarrow W_{\text{down}}^B P^\top$.

**c) Average, weighted by usage:**
 $$W_{\text{merged}} = \frac{\sum_i f_i\, W_i}{\sum_i f_i}$$
 where $f_i$ is the activation frequency or total gate weight. More refined options are Fisher-weighted averaging, TIES/DARE (treat the experts as deltas from their mean and resolve sign conflicts), or ZipIt (merges features within and across models).

**d) Fix the router.** Either keep all the original router rows and point every one in the group at the merged expert, adding the gate weights together when several are chosen. Or replace the rows with a single row: the mean of the group's rows, or the row that maximises the routing log-likelihood on calibration data.

**e) Optional:** compress the merged expert further with low-rank (option 3). That is the "then Compress" in MC-SMoE.

Minimal sketch of steps b–c:

```python
# experts: list of dicts with W_gate, W_up [d_ff x d], W_down [d x d_ff]; f: usage weights
from scipy.optimize import linear_sum_assignment
import numpy as np

def align(ref, e):
    # similarity between hidden neurons, using concatenated incoming/outgoing weights
    A = np.hstack([ref["W_gate"], ref["W_up"], ref["W_down"].T])
    B = np.hstack([e["W_gate"],  e["W_up"],  e["W_down"].T])
    _, perm = linear_sum_assignment(-(A @ B.T))   # maximise similarity
    return {"W_gate": e["W_gate"][perm], "W_up": e["W_up"][perm],
            "W_down": e["W_down"][:, perm]}

def merge(experts, f):
    ref = experts[int(np.argmax(f))]                # align to the most-used expert
    aligned = [ref] + [align(ref, e) for e in experts if e is not ref]
    order = [int(np.argmax(f))] + [i for i in range(len(f)) if i != np.argmax(f)]
    w = np.array([f[i] for i in order]) / sum(f)
    return {k: sum(wi * a[k] for wi, a in zip(w, aligned)) for k in ref}
```

The activation-based version, which correlates neuron outputs on calibration tokens instead of weights, is usually more accurate.

------

## Suggested combination for your case

1. Run Italian, English and task calibration sets and collect per-expert statistics in each layer.
2. **Delete** experts that are almost never used (e.g. those mainly for other languages), or replace them with a constant "novice".
3. **Merge** clusters of mid-usage experts that produce similar outputs. Your option 1 is the no-averaging version of this step.
4. Optionally make the merged or mid-importance experts **low-rank**.
5. **Heal** with a short distillation or LoRA run on IT/EN plus your Java, graph and optimisation data. Then evaluate on held-out benchmarks for each language and task.

Leave **shared experts** alone (DeepSeek-style models have them), and also the first and last MoE layers. Pruning there tends to hurt most.

The method names above (MC-SMoE, HC-SMoE, NAEE, D²-MoE, Sub-MoE, Git Re-Basin, ASVD/SVD-LLM) are from my own knowledge and I didn't look them up this time. MoNE is the only one I confirmed in this session. I can pull up the exact papers and their code repositories if you want to implement one.

# Question

Is it possible to use the Shapley Value to identify which is the best set of experts to select?
Is there some other power index more useful?

# Answer

Yes, Shapley values can be used for this. But Shapley measures how much each expert contributes on average, while you want the best set to keep, and those aren't the same question. For pruning, size-weighted semivalues (Beta Shapley), Banzhaf, interaction indices and indices based on minimal winning coalitions are usually more useful.

## 1. Setting up experts as a cooperative game

- **Players:** the experts in one MoE layer (I'd treat each layer as its own game; see section 4).
- **Coalition S:** the experts you keep. Router logits of removed experts are masked and top-k is renormalised over S.
- **Value v(S):** how well the layer or model works with only S. Good choices:
  - **Layer-local (cheap):** $v(S) = -\,\mathbb{E}_h \|y_{\text{full}}(h) - y_S(h)\|^2$ on cached hidden states $h$ from your IT/EN/task calibration mix. Each evaluation is one MoE-layer forward pass, with no full-model run.
  - **End-to-end (accurate, costly):** $v(S) = -\mathrm{KL}(p_{\text{full}} \,\|\, p_S)$ on next-token distributions, or task accuracy.

The Shapley value of expert $i$ is its marginal contribution $v(S\cup\{i\}) - v(S)$, averaged over all orderings. Computing it exactly takes $2^n$ evaluations, so for 64–256 experts you have to estimate it:

- **Monte Carlo over permutations**, with truncation (TMC-Shapley): stop a permutation once the remaining marginals are negligible.
- **KernelSHAP**, a weighted regression over sampled coalitions.
- **Stratified sampling** by coalition size.

With the layer-local value this is affordable. One permutation costs n layer evaluations, and a few hundred to a few thousand permutations usually make the ranking stable.

## 2. Why "top-k by Shapley" isn't automatically the best set

Shapley averages over **all** coalition sizes, from 0 experts to all of them. You will deploy one size (say, keep 32 of 64). Interactions also matter:

- **Redundant experts** (A and B do the same thing) each get a moderate Shapley value, because each one matters only when the other is missing. Ranking by Shapley may keep both or drop both. Really you should keep one and drop or merge the other.
- **Complementary experts** (useful only together) are the opposite case.

So use the index to **rank and screen**, then choose the final set by searching combinations directly: greedy or beam search seeded by the ranking, checked against $v(S)$ at your target size.

## 3. Alternatives that fit better

| Index                                                        | What it does                              | Why it helps here                                            |
| ------------------------------------------------------------ | ----------------------------------------- | ------------------------------------------------------------ |
| **Banzhaf value**                                            | Weights all coalitions equally            | More robust when v(S) is noisy (sampled calibration batches); in the Data Banzhaf work it was the most robust semivalue. Can be estimated cheaply with Maximum Sample Reuse (MSR): every sampled coalition updates every expert. |
| **Beta Shapley / size-specific semivalue**                   | Weights coalitions by size                | **The most directly useful.** Put the weight on coalitions near your target size k, i.e. measure $v(S\cup\{i\})-v(S)$ only for $\lvert S\rvert \approx k-1$. That is "how much does expert i matter given that about k experts are kept". |
| **Shapley / Banzhaf interaction index** (Shapley–Taylor, Faith-Shap) | Pairwise (or higher-order) synergy        | **Negative interaction means redundancy**, so those pairs are your merge candidates (option 4 from the previous answer). Positive interaction marks experts that must be kept or removed together. |
| **Shapley–Shubik / Banzhaf power index** (simple game)       | Pivotality in a yes/no game               | Define v(S)=1 if S keeps quality ≥ a threshold (e.g. ≥98% of the original on IT and EN), else 0. The index then gives how often an expert is the one that tips a coalition over the line. This matches a constraint like "max 2% drop". |
| **Holler (Public Good) / Deegan–Packel**                     | Count only **minimal winning coalitions** | Conceptually the closest to pruning: the smallest sets of experts that still pass the threshold. Hard to compute exactly, but a sampled version (find minimal sets by greedy removal from random orders) works. |
| Core / nucleolus                                             | Stable payoff allocations                 | Not useful here.                                             |

## 4. Recommended pipeline

1. **Cache** each MoE layer's inputs on a balanced calibration mix: Italian + English × your tasks, including the Java, graph and optimisation data.
2. **For each layer**, estimate a **size-weighted Banzhaf/Beta-Shapley value** with the layer-local $v(S)$, concentrating samples near the target size k.
3. **Estimate pairwise interactions** only among the candidates near the cut-off. Strongly negative pairs get **merged**; strongly positive pairs get kept or dropped together.
4. **Choose S per layer** by beam search seeded with the ranking. Check it with the threshold game (≥ X% of quality kept).
5. **Allocate the budget across layers.** Layers differ in how much redundancy they have. Use each layer's curve of $v$ against $\lvert S\rvert$ to decide how many experts to keep in each layer (like water-filling: take experts from the layers where removing them costs least).
6. **Validate end-to-end** on held-out IT/EN and task benchmarks, then heal (distil or LoRA).

You can also score languages separately. Compute the index with $v_{\text{IT}}$ and $v_{\text{EN}}$ and take the **minimum** of the two, so no expert that only one language depends on gets pruned.

The references here (Neuron Shapley, TMC-Shapley, Data Banzhaf with MSR, Beta Shapley, Shapley–Taylor/Faith-Shap) are from my own knowledge and I didn't look them up this time. If you'd like, I can write a working implementation of the layer-local Banzhaf/Beta-Shapley estimator for a specific model (e.g. Mixtral, Qwen-MoE, DeepSeek-MoE).

