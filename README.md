# How Large Language Models Work

> A plain-language guide for applied AI engineers: intuition first, then the detail. Diagrams, interview answers and a one-page revision sheet included.

**Short on time?** Jump to the [quick revision sheet](#quick-revision-sheet) or the [interview questions](#interview-questions-with-short-answers).

## Contents

- [Before transformers: a short history](#before-transformers-a-short-history)
- [1. What an LLM is](#1-what-an-llm-is)
- [2. Tokens](#2-tokens)
- [3. Embeddings: turning tokens into numbers](#3-embeddings-turning-tokens-into-numbers)
- [4. Neural networks and how they learn](#4-neural-networks-and-how-they-learn)
- [5. Attention](#5-attention)
- [6. Inside the transformer](#6-inside-the-transformer)
- [7. From raw text to assistant](#7-from-raw-text-to-assistant)
- [8. Generating text](#8-generating-text)
- [9. Context window and prompting](#9-context-window-and-prompting)
- [10. Limits and risks](#10-limits-and-risks)
- [11. Building with LLMs](#11-building-with-llms)
- [12. Evals and reliability](#12-evals-and-reliability)
- [13. RAG in practice](#13-rag-in-practice)
- [14. Tools and agents](#14-tools-and-agents)
- [15. Cost, speed and model adaptation](#15-cost-speed-and-model-adaptation)
- [Quick revision sheet](#quick-revision-sheet)
- [Interview questions with short answers](#interview-questions-with-short-answers)
- [Recap and next steps](#recap-and-next-steps)
- [Glossary of other common terms](#glossary-of-other-common-terms)

A large language model (LLM) is a neural network that predicts the next piece of text, over and over. This tutorial is for people who can read code and basic math but are new to AI. Read it in order: each section uses ideas from the ones before it.

---

## Before transformers: a short history

The main language models before 2017 were **recurrent neural networks (RNNs)**, including an improved version called **LSTM**. An RNN reads one token at a time and carries a running summary, like remembering a book using only one page of notes.

That caused two problems. Details from far back faded from the summary. And because each step waited for the one before, training was hard to run in parallel.

Attention was added to RNNs around 2014, mainly for translation, so the model could look back at specific words. The 2017 **transformer** went further: it dropped recurrence and relied on attention.

|  | RNN | Transformer |
| --- | --- | --- |
| Reads the text | One token after another | All tokens together in training and prompt reading |
| Links distant words | Through a fading summary | Directly, through attention |
| Parallel training | Limited | Strong, so it scales to huge datasets |

Transformers still generate answers one token at a time.

---

## 1. What an LLM is

An LLM is a function: text goes in, and a probability for every possible next piece of text comes out.

**Think of it as:** your phone’s autocomplete, grown enormously more capable.

```text
input:  "The animal didn't cross the street because it was too"
output: " wide" 0.41 | " tired" 0.33 | " busy" 0.12 | ... (illustrative)
```

To write a paragraph, a program picks one option, appends it to the input, and runs the model again.

```python
text = prompt
while not finished:
    probs = model(text)        # scores every possible next piece
    next_piece = choose(probs)
    text += next_piece
```

The name describes it. **Model**: a mathematical function fitted to data. **Language**: the data is mostly text. **Large**: the function has billions of adjustable numbers.

Predicting the next word well is harder than it sounds. To finish a proof, a bug fix or a translation, the model has to pick up grammar, facts and some patterns of reasoning. Nobody programs those in; they are learned because they reduce prediction errors.

---

## 2. Tokens

Models read **tokens**, not words or letters. A token is a common chunk of text, and each one has an ID number.

**Think of it as:** LEGO bricks. A limited set of pieces can build any word, including ones never seen before.

```text
"Tokenization isn't magic."
-> ["Token", "ization", " isn", "'t", " magic", "."]     (illustrative split)
-> [4421, 2860, 2125, 956, 11204, 13]                 (made-up IDs)
```

The fixed list of all tokens is the **vocabulary**, typically tens of thousands to a few hundred thousand entries. It is built before training, often with **byte-pair encoding (BPE)**: start from single bytes and keep merging the most frequent neighbouring pair.

**No unknown tokens.** A token outside the vocabulary would have no embedding, so the model could not process it. This is the **out-of-vocabulary (OOV)** problem. Most modern LLM tokenizers avoid it by including all 256 possible bytes as basic tokens (**byte-level BPE** or **byte fallback**). A new word, a typo or an emoji is simply split into smaller known pieces, down to single bytes if needed. Some older models instead used a catch-all “unknown” token.

Known to the tokenizer does not mean well learned by the model. A few tokens that rarely appeared in training can cause odd behaviour; they are nicknamed **glitch tokens**.

Why it matters:

- In English, one token is roughly three quarters of a word. Other languages and code can use more.
- Cost, speed and length limits are all counted in tokens.
- The model sees chunks, not letters. That is one reason it can miscount the letters in a word.

---

## 3. Embeddings: turning tokens into numbers

A token ID is only a label, so the model swaps each one for a **vector**: a list of hundreds or thousands of numbers. This vector is its **embedding**.

Think of it as coordinates on a map of meaning. Tokens used in similar ways end up close together.

```text
cat    -> [ 0.8,  0.6, -0.1, ...]
kitten -> [ 0.7,  0.7, -0.1, ...]   near "cat"
invoice-> [-0.5,  0.1,  0.9, ...]   far from both
```

Closeness is usually measured with **cosine similarity**, which asks whether two vectors point the same way:

```math
\text{similarity}(a,b)=\frac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert}
```

The numbers are not hand-written. They start random and are adjusted during training. The model also needs to know word order, so **position information** is added or mixed in. Otherwise “dog bites man” and “man bites dog” would look alike.

**The technical picture.** Each embedding is a point in a high-dimensional **embedding space** (or vector space) with d dimensions, such as 768. Closeness in this space reflects **semantic similarity**, meaning similarity of meaning or use.

| Measure | What it compares |
| --- | --- |
| Cosine similarity | The angle between two vectors; length is ignored |
| Dot product | Angle and length together; used inside attention (section 5) |
| Euclidean distance | The straight-line distance between the two points |

If all vectors are scaled to length 1 (**normalized**), all three rank neighbours in the same order.

Three terms worth separating in an interview:

- **Token embedding:** the starting vector looked up for a token. “bank” gets the same one in every sentence.
- **Contextual embedding:** the vector after the transformer blocks have mixed in context. “river bank” and “bank loan” now differ.
- **Text embedding:** a single vector for a whole sentence or passage, usually from a dedicated embedding model. RAG search uses these (section 13).

---

## 4. Neural networks and how they learn

A neural network is a long chain of simple math operations whose settings are learned from examples. The basic unit is a **layer**: multiply by a table of numbers, add an offset, then bend the result with a non-linear function.

**Think of it as:** a mixing board with billions of dials. Training is walking downhill in fog: feel the slope, take a small step, repeat.

```math
y = f(Wx + b)
```

Here x is the input vector, W and b are learned numbers called **parameters** (or weights), and f is the bend. Without f, any stack of layers would collapse into a single multiplication.

The raw output is one score per vocabulary token, called a **logit**. The **softmax** function turns logits into probabilities that add to 1:

```math
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
```

For example, logits of 2, 1 and 0 become probabilities of about 0.67, 0.24 and 0.09.

Learning repeats four steps, billions of times over batches of text:

1. **Predict** the next token.
2. **Measure the error**, called the **loss**: -log(probability given to the true token). Giving it 0.67 costs 0.41; giving it 0.09 costs 2.41.
3. **Backpropagate**: compute how each parameter contributed to the error. That set of directions is the **gradient**.
4. **Update** every parameter a small step against the gradient (**gradient descent**). The step size is the **learning rate**.

**What is left after training.** The weights start random, and gradient descent adjusts them until predictions are good. They are then saved and frozen. Those saved numbers, together with the code that runs them and the tokenizer, are the model. When you ask a question, it is answered by running your text through these fixed weights; no backpropagation happens. **Fine-tuning** means running the same learning loop again, starting from already trained weights, usually on a smaller, targeted dataset.

---

## 5. Attention

**Attention** lets each token look at earlier tokens and pull in what is relevant. Take “The animal didn’t cross the street because it was too wide”. Here **it** means the street, so at “wide” the model needs to connect “it” and “wide” with “street”. Change the last word to “tired”, and **it** means the animal.

**Think of it as:** searching a library. Your question is the query, the labels on the book spines are the keys, and the contents are the values. Better matches contribute more.

```mermaid
flowchart LR
    subgraph W["... because it was too WIDE"]
        direction LR
        w((wide)) == strong ==> s[street]
        w -. weaker .-> i1[it]
    end
    subgraph T["... because it was too TIRED"]
        direction LR
        t((tired)) == strong ==> a[animal]
        t -. weaker .-> i2[it]
    end
```

*The last word changes what "it" points to. Line weights are illustrative.*

Each token produces three vectors:

| Vector | Plain meaning |
| --- | --- |
| Query (Q) | What am I looking for? |
| Key (K) | What do I offer? |
| Value (V) | What I pass on if picked |

A token compares its query with the keys, turns the scores into weights with softmax, and takes a weighted average of the values:

```math
\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^{T}}{\sqrt{d_k}}\right)V
```

The division by the square root of the key size keeps scores from growing too large.

**Causal mask, in plain words:** a rule that each token may look only at itself and the tokens before it, never at later ones. It is like reading a sentence with the rest covered by your hand. In “The cat sat”, “cat” can see “The” and “cat”, but not “sat”. This matters because the model is learning to predict what comes next, so seeing it would be cheating.

**Attention head, in plain words:** one independent copy of the attention calculation, with its own query, key and value weights. Think of several readers going over the same sentence, each watching for something different: one for what “it” refers to, another for which adjective goes with which noun. Their findings are combined at the end. Nobody assigns these jobs; they emerge in training and are often less tidy than this.

A model runs many heads in parallel and then combines their results. The design comes from the 2017 paper [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

### Where position information lives

The token embedding lookup knows nothing about position, and attention by itself has no sense of order. (The causal mask limits which tokens can be seen, but not how far away each one is.) So position has to be supplied.

| Method | Where position goes | What is stored |
| --- | --- | --- |
| **Position embeddings** (original transformer, GPT-2) | A position vector is added to the token embedding, once, before the first block | A fixed sine and cosine pattern (original), or a learned table (GPT-2: 1,024 × 768) |
| **RoPE, rotary position embedding** (many modern models) | Inside every attention layer, query and key vectors are rotated by an angle based on position | No learned table; the angles come from a formula |

With position embeddings:

```text
input to block 1 = token embedding("dog") + position vector(1)
```

“dog” at position 1 and “dog” at position 3 therefore enter the model as different vectors. The position information then travels through the layers mixed into each token’s vector.

With RoPE, the match between a query and a key depends on their content and on **how far apart** the two tokens are, which is usually what matters in language.

**Interview version:** “Self-attention is order-agnostic by itself, so transformers inject position, either by adding position embeddings at the input or by applying RoPE to queries and keys.”

---

## 6. Inside the transformer

A **transformer block** is attention followed by a small feed-forward network. Shortcut (**residual**) connections and normalization keep deep stacks trainable, and an LLM stacks dozens of these blocks. Parts marked **(optional)** can be skipped on a first read.

**Think of it as:** a meeting, then desk work. In attention, tokens share information; in the feed-forward network, each one goes off and processes what it heard.

### What is inside a transformer block

Each block has two main parts. **Attention** moves information between tokens. The **feed-forward network (FFN)** then processes each token on its own.

| Order | Layer in the block | Job |
| --- | --- | --- |
| 1 | Layer normalization | Keeps numbers in a stable range |
| 2 | Multi-head attention | Gathers context from other tokens |
| 3 | Residual add | Adds the result to the input, so nothing is lost |
| 4 | Layer normalization | Stabilizes again |
| 5 | Feed-forward network | Transforms each token’s vector |
| 6 | Residual add | Adds the result back |

This is the common modern order; the original 2017 design normalized after each add.

```mermaid
flowchart TD
    In["Token vectors in"] --> N1["Layer normalization"] --> At["Multi-head attention"] --> P1(("add"))
    In -- shortcut --> P1
    P1 --> N2["Layer normalization"] --> F1
    subgraph FFN["Feed-forward network (GPT-2 small sizes)"]
        F1["Expand: 768 to 3,072"] --> F2["Filter: GELU"] --> F3["Shrink: 3,072 to 768"]
    end
    F3 --> P2(("add"))
    P1 -- shortcut --> P2
    P2 --> Out["To the next block"]
    classDef key fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#111
    class At,F1,F2,F3 key
```

### The feed-forward network: expand, filter, shrink

```math
\text{FFN}(x)=W_2\,f(W_1x+b_1)+b_2
```

1. **Expand** (W1): project the token’s vector into a wider space, often 4 times wider (768 to 3,072). This gives room to test for many patterns at once.
2. **Filter** (f, the activation, such as GELU): keep the signals that fire and suppress most of the rest. Without this bend, expand and shrink would collapse into one multiplication.
3. **Shrink** (W2): combine what survived back into the original size (3,072 to 768), ready for the next block.

The FFN is where much of the model’s factual knowledge appears to be stored. Each block has its own weights, so blocks can specialize: earlier ones tend to handle wording and grammar, later ones more abstract meaning. The weights are learned during training and do not change while you use the model.

Many recent models use a variant called **SwiGLU**, which has three weight matrices and a somewhat smaller expansion.

**Putting sections 1–****6** **together:**

```mermaid
flowchart TD
    A["Text so far"] --> B["Tokens<br/>chunks with ID numbers"]
    B --> C["Embeddings + position<br/>one vector per token"]
    C --> D["Transformer blocks, repeated<br/>attention, then feed-forward"]
    D --> E["Logits and softmax<br/>a probability for every token"]
    E --> F["Sample one token<br/>temperature, top-p"]
    F -- append and repeat --> A
    classDef key fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#111
    class D key
```

### Encoder, decoder and autoregressive models

The original transformer had two halves: an **encoder** that reads the input and a **decoder** that writes the output. Later models often use only one half.

| Type | How it sees text | Good at | Example |
| --- | --- | --- | --- |
| Encoder only | Both directions at once | Understanding: classification, search, embeddings | BERT |
| Decoder only | Only earlier tokens (causal mask) | Generating text | GPT |
| Encoder and decoder | Encoder reads everything; decoder generates while looking at it | Translation, summarization | T5 |

**Autoregressive** means each new token is predicted from the ones before it, then added to the input for the next step. Decoder models work this way, and most of today’s chat LLMs are decoder-based. This tutorial describes that kind.

<details>
<summary><b>Counting the parameters (optional)</b> - click to expand</summary>

Parameters grow with the number of layers times the **square** of the vector size (d), not just d times layers.

| Part | Parameters (ignoring small bias terms) |
| --- | --- |
| Attention: Q, K, V and output matrices | 4 × d × d per layer |
| FFN with 4× expansion: expand and shrink | 8 × d × d per layer |
| Token embeddings | vocabulary size × d, once |

Worked example, GPT-2 small (d = 768, 12 layers, 12 heads, 50,257 tokens, 1,024 positions), including bias terms:

| Part | Calculation | Parameters |
| --- | --- | --- |
| Token embeddings | 50,257 × 768 | 38,597,376 |
| Position embeddings | 1,024 × 768 | 786,432 |
| Attention, per layer | 4 × (768 × 768 + 768) | 2,362,368 |
| FFN, per layer | (768 × 3,072 + 3,072) + (3,072 × 768 + 768) | 4,722,432 |
| Normalization, per layer | 2 × 2 × 768 | 3,072 |
| All 12 layers | 12 × 7,087,872 | 85,054,464 |
| Final normalization | 2 × 768 | 1,536 |
| **Total** |  | **124,439,808** |

The FFN holds about two thirds of each block. Changing the number of heads does not change the count, because the heads split d between them. The output layer reuses the token embedding matrix here, so it adds nothing.

</details>

<details>
<summary><b>Mixture of experts (MoE) (optional)</b> - click to expand</summary>

A normal block has one FFN that every token passes through. An MoE block has several FFNs side by side, called **experts**, and each token uses only a few of them.

**Think of it as:** a dispatcher sending each job to two of eight workers, whose strengths developed on the job.

Each expert is a complete FFN with its own weights: it **expands** the token’s vector, **filters** it, and **shrinks** it back. For each token:

1. A small **router** (one more learned matrix) scores every expert for this token.
2. The top few, often 2, are picked. The rest do no work.
3. Each picked expert runs expand, filter, shrink.
4. Their outputs are blended, weighted by the router’s scores, into one vector for that token. It goes on to the next layer.

```text
                 router scores
token vector --> E1 0.05 | E2 0.60 | E3 0.05 | E4 0.30

use E2 and E4, rescale their scores to add to 1:
output = 0.67 x E2(token) + 0.33 x E4(token)
```

**Why "expert" is a loose word.** Nobody tells one expert to handle nouns and another to handle code. All start with random weights. During training, the router learns where to send tokens, and each expert gets better at what it receives. Some end up leaning towards patterns such as punctuation or code, but many have no neat label.

The choice is made again for every token at every MoE layer, so one sentence can take many different routes.

**W****hy do it.** With 8 experts the size of the FFN above and 2 used per token, a layer stores about 37.8 million FFN parameters but uses only 9.4 million for each token. The model can hold more knowledge without a matching rise in compute, though every expert still takes up memory.

</details>

---

## 7. From raw text to assistant

Training happens in stages, and each changes how the model behaves.

**Think of it as:** first reading a whole library, then learning a job from examples, then improving from feedback.

1. **Pretraining.** Predict the next token across a huge body of text and code. This is **self-supervised**: the text supplies its own answers. It takes most of the compute and produces a **base model**, which continues text but does not reliably follow instructions.
2. **Instruction tuning** (supervised fine-tuning). Train on examples of requests paired with good responses.
3. **Preference tuning.** People or AI judges rank responses, and the model is pushed toward the preferred ones. Common methods are **RLHF** (reinforcement learning from human feedback) and **DPO** (direct preference optimization).
4. **Reasoning training** (in many recent models). Reinforcement learning on tasks with checkable answers, such as math and tests for code, teaches the model to work through steps before answering.

**Scaling laws** are the observation that loss falls predictably as parameters, data and compute grow. The model’s knowledge stops at its **training cutoff**.

### Why does it answer instead of echoing my question?

If the model only predicts the next token, why does "What is the capital of France?" get "Paris" and not another question like "What is the capital of Spain?" A common guess is that attention causes it: that queries are matched against queries, or that the query, key and value vectors somehow turn a question into an answer. That is not what happens.

**Next token is not the same as similar text.** The model does not output something similar to its input. It outputs what is likely to come next. Text is full of question-then-answer patterns (FAQs, forums, textbooks, interviews), so after a question the likely continuation is often an answer. Similarity, as with the embeddings in section 3, and continuation are different tasks.

**Attention is for reading the prompt.** At each position, the query vector is compared with the key vectors of the earlier tokens to decide which of them to pull information from (their values). That is how the model works out that "France" matters for "capital". Queries are matched against keys, not against other queries. This builds the model's understanding of the prompt, but it does not decide whether the reply is an answer or another question.

**Training supplies the habit of answering.**

| Stage | What it teaches | What you see |
| --- | --- | --- |
| Pretraining | Continue text plausibly | A base model often continues a question with more questions, because a list of quiz questions is a plausible continuation |
| Instruction tuning | Examples shaped "user asks, assistant answers" | The text after a user turn is a helpful reply |
| Preference tuning (RLHF and similar) | Replies people rate as good | Answers that are accurate, on topic and well formatted |

**The chat template helps.** Your message is wrapped in special markers such as `user:` and `assistant:`, and the model writes the text that follows the assistant marker. The same passage can be treated differently depending on which role it appears under.

**Remember:** attention gives the model understanding, and fine-tuning gives it the habit of answering. Next-token prediction is still the only mechanism.

---

## 8. Generating text

Using a trained model is called **inference**: the weights stay fixed, and tokens come out one at a time. How the next token is chosen changes the output.

**Think of it as:** ordering at a café. Low temperature picks your usual; high temperature tries something new.

**Temperature** divides the logits before softmax. Using the logits 2, 1 and 0 from section 4:

| Temperature | Probabilities | Effect |
| --- | --- | --- |
| 0.5 | 0.87, 0.12, 0.02 | Focused, predictable |
| 1.0 | 0.67, 0.24, 0.09 | As learned |
| 2.0 | 0.51, 0.31, 0.19 | Varied, more mistakes |

Temperature 0 means always take the top token. **Top-k** and **top-p** sampling also cut off unlikely tokens before choosing.

Because choices are sampled, the same prompt can give different answers. Speed has two parts: time to read the prompt, then time per output token. A **KV cache** saves the keys and values of earlier tokens so they are not recomputed.

---

## 9. Context window and prompting

The **context window** is the maximum number of tokens the model can work with at once: instructions, chat history, documents and its own reply.

**Think of it as:** a desk. The model can work only with what is on it right now.

The model does not learn from your chat. Its weights are unchanged, and it “remembers” earlier turns only because the application sends them again. Longer-term memory features save notes and put them back into the context.

A **prompt** is everything you put in that window. A **system prompt** holds standing instructions. To get better results:

- State the goal, the audience and what a good answer looks like.
- Include the relevant facts and files; do not assume the model has them.
- Show an example or two (**few-shot** prompting).
- For hard problems, let it reason before answering.

```text
Weak:   Fix this function.
Better: This Python function should return unique emails, case-insensitive.
        It currently keeps duplicates like A@x.com and a@x.com.
        Fix it and add one test.
```

### Types of prompting

A “shot” is a worked example placed in the prompt.

| Type | What you give | Example |
| --- | --- | --- |
| Zero-shot | The task only | “Label this review positive or negative: Great battery.” |
| One-shot (single-shot) | One example, then the task | “‘Broke in a day’ is negative. Now label: Great battery.” |
| Few-shot (multi-shot) | Several examples, then the task | Three labelled reviews, then the new one |
| Chain-of-thought | A request, or examples, showing the reasoning steps | “Work through it step by step, then give the answer.” |

**Chain-of-thought (CoT)** helps because each written step becomes input for the next, giving the model room to work before it commits. It costs more tokens and time, and the written steps may not reflect exactly how the answer was reached. Reasoning models do much of this without being asked.

**In-context learning** is the general name for picking up a task from the prompt alone. No weights change.

---

## 10. Limits and risks

An LLM produces plausible text, and plausible is not the same as true.

**Think of it as:** a confident student who would rather guess than leave an exam question blank.

| Limit | What happens | What helps |
| --- | --- | --- |
| Hallucination | Confident, invented facts or citations | Give sources; verify claims |
| Stale knowledge | Unaware of events after the cutoff | Search or retrieval |
| Arithmetic and counting | Slips on exact work | Let it run code |
| Long inputs | Details get missed | Send only what matters; restate the key points |
| Bias | Repeats patterns in training data | Test on varied cases |
| Prompt injection | Hidden instructions in a web page or file hijack it | Limit permissions; require approval for risky actions |

Treat output like work from a fast, well-read colleague who sometimes guesses: check it in proportion to the stakes.

---

## 11. Building with LLMs

Most applications leave the model as it is and improve what goes around it. Start with the simplest option that works.

This is the overview; sections 12–15 go into the details.

| Technique | What it does | Use it when |
| --- | --- | --- |
| Prompting | Instructions and examples | Always start here |
| RAG (retrieval-augmented generation) | Finds relevant documents, often by embedding similarity, and adds them to the prompt | Answers depend on your own or recent data |
| Tool use | The model asks your code to run a search, query or calculation | It needs live data or actions |
| Agents | The model uses tools in a loop until a goal is met | Multi-step tasks where the path isn’t known in advance |
| Fine-tuning | Further training on your examples | You need a consistent style or narrow skill that prompting can’t reach |

**MCP** (Model Context Protocol) is an open standard for connecting models to tools and data.

Choosing a model is a trade-off between quality, speed and cost. Some models are **closed** (used through an API); others are **open-weight** (you can download and run them).

---

## 12. Evals and reliability

The same input can give different outputs, so you measure quality over many examples instead of testing once.

**Think of it as:** unit tests, but scored as a pass rate because answers vary.

| Term | Meaning |
| --- | --- |
| Golden dataset | A fixed set of real inputs with expected answers or pass criteria |
| Code check | A rule a program can verify: valid JSON, correct number, test passes |
| LLM-as-judge | A second model grades outputs against a rubric; spot-check it against human grades |
| Regression test | Rerunning the set after a change to catch things that broke |
| Groundedness | Whether each claim is supported by the sources given |
| Guardrails | Checks that block or repair bad inputs and outputs |
| Tracing (observability) | A record of each prompt, tool call, output, latency and cost |

**Worked example.** A support bot answers 50 saved questions. Version A passes 41 (82%). You change the prompt and version B passes 45 (90%). Before shipping, check whether any question that A passed now fails. A higher average can hide new failures.

---

## 13. RAG in practice

RAG is an open-book exam: find the right pages first, then let the model answer from them.

```mermaid
flowchart TB
    subgraph P["Prepare once"]
        direction LR
        A[Documents] --> B[Chunk] --> C[Embed] --> V[(Vector database)]
    end
    subgraph Q["For each question"]
        direction LR
        E[Question] --> R[Retrieve] --> K[Rerank] --> G[Answer and cite]
    end
    V --> R
```

**Prepare once:**

1. **Chunk** documents into passages, for example a few hundred tokens with some overlap.
2. **Embed** each chunk.
3. **Index** the vectors in a **vector database**.

**For each question:**

1. **Retrieve** candidates. **Hybrid search** combines keyword matching (good for names and error codes) with embedding similarity (good for meaning).
2. **Rerank** them with a slower, more accurate model and keep the best few.
3. **Generate** an answer from those chunks, with **citations** back to them.

**Worked example.** “Can I expense a monitor?” retrieves the equipment section of a policy, and the model answers from it and cites it. If the answer is wrong, check retrieval first: was the right chunk found at all? Then check whether the model used it.

---

## 14. Tools and agents

A model only produces text. **Function calling** (tool use) lets that text be a request that your code carries out.

**Think of it as:** a new intern who can ask to use your systems, while you decide what they may touch.

You describe each tool with a name, a purpose and its inputs. The model replies with **structured output**, usually JSON that follows a schema:

```json
{"tool": "get_order_status", "arguments": {"order_id": "A123"}}
```

Your code validates the request, runs it, and sends the result back. An **agent** repeats this in a loop:

```python
while not done and steps < max_steps:
    reply = model(context)
    if reply.tool_call:
        context += reply + run(reply.tool_call)
    else:
        done = True
```

| Term | Meaning |
| --- | --- |
| Context engineering | Choosing what goes into the window at each step: instructions, history, documents, tool results |
| Agent memory | Notes saved outside the window and loaded when needed |
| Subagent | A separate agent given one subtask with its own context |
| Human in the loop | A person approves risky actions before they run |

**Worked example.** “Where is order A123?”: the model calls the status tool, reads “shipped”, then writes the reply. A refund would pause for human approval. Always cap the number of steps, and give tools only the permissions they need.

---

## 15. Cost, speed and model adaptation

Long prompts and long answers cost money and time, so measure both.

**Think of it as:** shipping a parcel. You trade off price, speed and how much you send. Quantization is like compressing a photo.

| Term | Meaning |
| --- | --- |
| Time to first token | Delay before the answer starts |
| Tokens per second | How fast the answer is written |
| Streaming | Showing tokens as they arrive |
| Prompt caching | Reusing the work done on a repeated prompt opening |
| Batching | Processing many requests together: better throughput, possibly slower replies |
| Model routing | Sending easy requests to a small model and hard ones to a large one |

You can also change or shrink the model itself:

| Technique | Intuition |
| --- | --- |
| LoRA | Freeze the original weights and train small add-on matrices |
| Distillation | Train a small model to imitate a large one |
| Quantization | Store weights with fewer bits, trading a little accuracy for memory and speed |
| Synthetic data | Generate training examples with a model, then filter them |

**Worked example.** A 70-billion-parameter model at 16 bits (2 bytes) per weight needs about 140 GB for weights alone. At 4 bits it needs about 35 GB.

---

## Quick revision sheet

| Topic | In one line | Think of it as |
| --- | --- | --- |
| LLM | Predicts the next token, repeatedly | Autocomplete |
| Token | A chunk of text with an ID | LEGO brick |
| Embedding | A token as a vector of meaning | Point on a map |
| Position | Added embeddings or RoPE supply word order | Seat numbers |
| Training | Predict, measure loss, backpropagate, update | Walking downhill in fog |
| Attention | Tokens pull in context using Q, K, V | Library search |
| Causal mask | No looking ahead | Covering the rest of the page |
| Multi-head | Several attention patterns in parallel | Several readers |
| FFN | Expand, filter, shrink each token | Brainstorm, pick, summarize |
| MoE | A router picks a few FFNs per token | Dispatcher |
| Training stages | Pretrain, instruct, prefer, reason | Study, practise, get feedback |
| Sampling | Temperature and top-p choose the token | Usual order or something new |
| Context window | What the model can see at once | A desk |
| Hallucination | Plausible but false | Guessing on an exam |
| RAG | Retrieve first, then answer | Open-book exam |
| Agent | Model uses tools in a loop | Intern with access |
| Evals | Pass rate over fixed examples | Unit tests |
| Fine-tuning | Further training from trained weights | On-the-job training |

---

## Interview questions with short answers

| Question | Short answer |
| --- | --- |
| Why did transformers replace RNNs? | They link distant tokens directly and train in parallel |
| What does attention do? | Lets each token gather relevant information from other tokens |
| Encoder or decoder? | Encoders read both directions to understand; decoders generate from earlier tokens |
| RAG or fine-tuning? | RAG supplies knowledge at question time; fine-tuning changes behaviour or style |
| Why do models hallucinate? | They produce likely text, and likely is not always true |
| Why are long contexts expensive? | Standard attention work grows roughly with the square of the length |
| What is in-context learning? | Learning a task from the prompt, with no weight updates |
| What is perplexity? | How surprised a model is by real text: the exponential of the average loss. Lower is better |

---

## Recap and next steps

The whole chain: text becomes **tokens**, tokens become **embeddings**, **transformer blocks** mix in context with attention, **softmax** gives next-token probabilities, one token is **sampled**, and the loop repeats. **Training** sets the numbers that make this work.

Check yourself:

- [ ] Why can a model struggle to count the letters in a word?
- [ ] What does attention add that embeddings alone lack?
- [ ] How does a base model differ from an assistant?
- [ ] Why does a model answer a question instead of producing a similar question?
- [ ] Why does a chatbot forget things in a new conversation?
- [ ] When would you use RAG instead of fine-tuning?

To go deeper:

- [3Blue1Brown: neural networks series](https://www.3blue1brown.com/topics/neural-networks) for visual intuition
- [Andrej Karpathy: Neural Networks, Zero to Hero](https://karpathy.ai/zero-to-hero.html) to build one in code
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) for attention, step by step
- [Hugging Face LLM course](https://huggingface.co/learn/llm-course) for hands-on practice

---

## Glossary of other common terms

| Term | Meaning |
| --- | --- |
| Alignment | Making a model’s behaviour match what people intend and consider safe |
| Batch | A group of examples processed before one weight update |
| Epoch | One full pass over the training data |
| Hyperparameter | A setting you choose rather than learn, such as learning rate or number of layers |
| Jailbreak | A prompt designed to get around a model’s safety rules |
| Multimodal | Handles more than text, such as images or audio |
| Overfitting | Memorizing training data and doing worse on new data |
| Reasoning (thinking) tokens | Tokens spent working through a problem before the final answer; they add cost and time |
| Train, validation and test split | Separate data for learning, for tuning choices and for the final check |
