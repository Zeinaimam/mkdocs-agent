# MkDocs Guide Agent (LangGraph + agentic RAG)

An agent that helps people use [MkDocs](https://github.com/mkdocs/mkdocs). It answers from the official MkDocs user guide through retrieval (RAG) and checks a clock when a question depends on today's date. It is built on the TA's lab *From LLM to Agent to RAG* (sections 9, 14 and 15).

| Part | Choice |
|---|---|
| Knowledge base | The 9 pages in `mkdocs/docs/user-guide/*.md` |
| Chunking | Our own heading splitter (`#`, `##`, `###`), code blocks kept whole, about 1,000 characters per chunk |
| Embedding model | `gemini-embedding-001` (Gemini API, free tier), 3,072 dimensions |
| Vector database | Chroma (saved on disk), **cosine** distance |
| Chat model | `qwen3:4b-instruct` running locally in Ollama |
| Agent | LangGraph loop with two tools: `search_mkdocs_docs(query)` and `get_time(timezone)` |
| Bonus | Streamlit chat app (`app.py`) with an agent-trace panel under every answer |

All code and saved outputs are in [`mkdocs_agent.ipynb`](mkdocs_agent.ipynb). The bonus chat app is in [`app.py`](app.py) (section 8).

---

## How to run it

1. Install [Ollama](https://ollama.com), then pull the chat model:
   ```bash
   ollama pull qwen3:4b-instruct
   ```
2. Clone this repo, and clone MkDocs inside it (the notebook reads `mkdocs/docs/user-guide`):
   ```bash
   git clone https://github.com/Zeinaimam/mkdocs-agent.git
   cd mkdocs-agent
   git clone --depth 1 https://github.com/mkdocs/mkdocs.git
   ```
3. Create a virtual environment (Python 3.12) and install the packages:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
   pip install -r packages.txt
   ```
4. Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey) and put it in a `.env` file next to the notebook:
   ```
   GOOGLE_API_KEY=your-key-here
   ```
5. Open `mkdocs_agent.ipynb` and run the cells from top to bottom. Embedding the 144 chunks takes about 2 minutes, because of the free-tier rate limit (see deliverable 3). The vectors are then cached in `chunk_vectors_<hash>.npy`, so later runs make no embedding calls for the documents.

---

## 1. Chunking method

**Choice:** heading-aware chunking with a size limit, in three steps.

1. **Split at headings** (`#`, `##`, `###`) with a small splitter of our own. It keeps each section's text exactly as written, and it ignores `#` lines inside code blocks (YAML and shell comments).
2. **Keep code blocks whole.** Each fenced code block is one unit that is never split. Only the prose around it is split (`RecursiveCharacterTextSplitter`), and the pieces are packed into chunks of up to about 1,000 characters, with no overlap.
3. **Prefix every chunk with its heading path**, for example `[Configuration > Project information > site_name]`. The file name and the section are also saved as metadata.

**Why: the lab's method did not fit these pages.** The lab splits at every `##` heading, which worked for its short handbook pages. We measured the MkDocs pages first:

| Page | Characters | `##` sections | `###` sections |
|---|---:|---:|---:|
| configuration.md | 43,559 | 9 | 32 |
| writing-your-docs.md | 19,338 | 2 | 6 |
| deploying-your-docs.md | 9,434 | 5 | 3 |
| choosing-your-theme.md | 8,672 | 3 | 0 |
| customizing-your-theme.md | 8,308 | 2 | 2 |
| other 4 pages | 159 to 3,229 | 0 to 4 | 0 to 2 |

Splitting at `##` gave only 36 chunks, from 20 to 13,228 characters. In `configuration.md`, the real topics (one per setting) sit at the `###` level. A 13,000-character chunk gets one vector for many topics, so it matches any single question poorly, and it goes past the embedding model's input limit (about 2,048 tokens, roughly 8,000 characters), so its end would never be searchable.

**Why the two extra rules (found by testing):**

- *Code blocks cut in half.* A first version let LangChain's Markdown splitter cut the whole text to size. 33 of its 151 chunks had a code block cut in half. Many answers are YAML snippets, and half a snippet is a wrong answer, so code blocks are now taken out first and never split.
- *Lost blank lines.* LangChain's `MarkdownHeaderTextSplitter` drops the blank lines between paragraphs. The docs are hard-wrapped at about 80 characters, so without blank lines the size splitter could cut in the middle of a sentence. Our own heading splitter keeps the text as written.

| | Lab method (`##` only) | First attempt | **Final method** |
|---|---:|---:|---:|
| Chunks | 36 | 151 | **150** |
| Smallest | 20 chars | 45 chars | **44 chars** |
| Median | not measured | 760 chars | **735 chars** |
| Largest | 13,228 chars | 1,098 chars | **1,060 chars** |
| Code blocks cut in half | not measured | 33 | **0** |

The final method also finds exactly the 9 page titles, so no code comment was taken for a heading.

---

## 2. Chunk cleaning

Cleaning removes link syntax and decoration from the **prose** of each chunk. Code blocks, inline code and the heading-path line are never touched. The rules come from counting what each kind of noise looked like in the chunks:

| Noise (count found) | Rule | Why |
|---|---|---|
| Link definitions `[x]: url` (101) | Delete the line, only when it has a label, a colon and exactly one URL or path | Pure noise. They sit at the bottom of each page and get attached to whichever section comes last |
| Inline links `[text](url)` (58) | Keep the text, drop the URL | A URL means nothing to a semantic search |
| Reference links `[text][ref]` (26) and shortcut links `[text]` | Keep the text | Same reason |
| Images `![alt](url)` (5) | Keep the alt text | The URL adds nothing |
| `---` rules (10) | Delete | Decoration |
| HTML tags (31) | Strip in prose only | Most of them (`<script>`, `<div>`, `<link>`) are inside code examples that real answers need |
| `NOTE:` / `WARNING:` lines (22) | Keep | The word tells the reader how much the sentence matters |
| Trailing spaces, extra blank lines | Normalize | Cosmetic |
| Chunks left with no text (6) | Drop | Five held only link definitions, one held only "A detailed guide." |

The assignment mentions admonition markers like `!!! note`. This version of the MkDocs docs has **none** (0 on every page). It writes notes as plain `NOTE:` and `WARNING:` lines, which we keep.

**Result:** 150 → 144 chunks, and 100,866 → 92,724 characters (8.1% less), with 0 code blocks broken and 0 inline code spans changed.

**Two bugs found by reading the output, and fixed:**

1. The first link-definition rule deleted any line starting with `[label]:`. It removed a real sentence from the GitHub Pages chunk (`[types of GitHub Pages sites]: Project Pages sites, and User and Organization`). An audit of every line the old rule matched showed this was the only wrong deletion. The rule now requires exactly one URL or path after the colon.
2. The link rules also changed inline code in the prose: `` `[link](/dir2/bar.md)` `` became `` `link` `` and `` `['search']` `` lost its brackets. Inline code spans are now hidden behind placeholders before cleaning and restored after it.

Lesson: we checked what each rule *changed*, not only how many matches it found.

**Known limitations:** a four-backtick fence in `writing-your-docs.md` (a code block that documents Markdown) is not treated as nested, though it damages no chunk. `cli.md` holds only a `::: mkdocs-click` plugin directive (its real content is generated at build time), so that chunk carries no useful text.

---

## 3. Embedding model

**Choice:** `gemini-embedding-001` through the Gemini API (free tier), via `langchain-google-genai`.

- It is the stable, generally available Gemini embedding model, and the TA recommended it.
- It is free and needs no local download.
- Its input limit (about 2,048 tokens) is far above our largest chunk (1,060 characters).
- Chunks are embedded as documents (`embed_documents`) and questions as queries (`embed_query`), the correct pairing for retrieval.

**Check:** all 144 chunks became vectors of shape `(144, 3072)`, and the right section ranked first for each test question:

| Question | Best chunk | Cosine similarity |
|---|---|---:|
| How do I add a page to the navigation? | Writing your docs > File layout > Configure Pages and Navigation | 0.745 |
| How do I set the copyright line in mkdocs.yml? | Configuration > Project information > copyright | 0.760 |
| How do I deploy my docs to GitHub Pages? | Deploying your docs > GitHub Pages > Project Pages | 0.795 |

**Rate limit:** the free tier allows 100 embedding requests per minute, and each chunk counts as one request, so embedding all 144 at once returned `429 RESOURCE_EXHAUSTED`. The notebook embeds in batches of 40 with a 30-second pause and retries on a 429. The vectors are cached in a file named after a hash of the chunk text (`chunk_vectors_<hash>.npy`). If the text changes, the hash changes, and the chunks are embedded again automatically. (An earlier cache keyed only on the number of chunks reused stale vectors after the cleaning fixes. That is why the hash was added.)

---

## 4. Vector database and distance metric

**Choice:** Chroma (`chromadb.PersistentClient`, saved in `chroma_db/`), with **cosine** distance.

- It saves to disk, so the agent can reload it without embedding again.
- It stores each chunk's `source` file and heading `section` next to its vector, so answers can cite them. (FAISS, the main alternative, has no built-in metadata storage.)
- It runs locally and installs with pip.

**Why cosine:** a text embedding carries its meaning in the vector's direction, and its length means nothing, so the angle is the right measure (lab section 13). Chroma's default metric is L2 (Euclidean), so cosine is set explicitly when the collection is created:

```python
collection = client.create_collection("mkdocs_guide", metadata={"hnsw:space": "cosine"})
```

Chroma returns a cosine **distance** (1 − cosine similarity, lower is closer). The notebook converts it back, and the scores match the earlier numpy calculation exactly (0.745, 0.725 and 0.722 for the navigation question). The saved vectors are added directly, so building the database makes no API calls.

---

## 5. Sample questions and the context the vector DB returned

Six questions, the top 3 chunks for each (`k=3`). The full context is in the collapsible sections below, copied from the notebook output.

| Question | Type | Top chunk | Similarity | Right context? |
|---|---|---|---:|---|
| How do I add a page to the navigation? | Docs only | Writing your docs > File layout > Configure Pages and Navigation | 0.745 | Yes. All 3 hits are the `nav` section with its examples |
| What's today's date? | Time only | MkDocs Installation > Requirements | 0.581 | No, unrelated, as expected: the docs can't know the date |
| Give me the copyright line for my mkdocs.yml with the current year. | Both | Configuration > Project information > copyright | 0.738 | The right setting, but no example line, and no year. The year must come from the clock |
| Hi, what can you help me with? | No tool | Configuration (page intro) | 0.640 | No, unrelated, as expected |
| How do I deploy my docs to GitHub Pages? | Docs only | Deploying your docs > GitHub Pages > Project Pages | 0.795 | Yes, it holds `mkdocs gh-deploy` |
| How do I change the theme of my site? | Docs only | Choosing your Theme | 0.705 | Yes, it holds `theme: name: readthedocs` |

**What this shows:** relevant chunks scored about 0.70 to 0.80, and unrelated ones about 0.58 to 0.69. The ranges overlap (the unrelated 2nd and 3rd hits for the copyright question reached 0.69), so a fixed similarity cutoff could not decide when to search. That decision has to come from the agent itself, which is the point of agentic RAG (deliverables 6 and 7).

<details>
<summary><b>How do I add a page to the navigation?</b></summary>

~~~~text
Source: writing-your-docs.md | Section: Writing your docs > File layout > Configure Pages and Navigation | similarity: 0.745
[Writing your docs > File layout > Configure Pages and Navigation]
The nav configuration setting in your `mkdocs.yml` file
defines which pages are included in the global site navigation menu as well as
the structure of that menu. If not provided, the navigation will be
automatically created by discovering all the Markdown files in the
documentation directory. An automatically created
navigation configuration will always be sorted alphanumerically by file name
(except that index files will always be listed first within a sub-section). You
will need to manually define your navigation configuration if you would like
your navigation menu sorted differently.

A minimal navigation configuration could look like this:

```yaml
nav:
  - index.md
  - about.md
```

---

Source: writing-your-docs.md | Section: Writing your docs > File layout > Configure Pages and Navigation | similarity: 0.725
[Writing your docs > File layout > Configure Pages and Navigation]
```yaml
nav:
  - Home: index.md
  - User Guide:
    - Writing your docs: writing-your-docs.md
    - Styling your docs: styling-your-docs.md
  - About:
    - License: license.md
    - Release Notes: release-notes.md
```

---

Source: writing-your-docs.md | Section: Writing your docs > File layout > Configure Pages and Navigation | similarity: 0.722
[Writing your docs > File layout > Configure Pages and Navigation]
All paths in the navigation configuration must be relative to the `docs_dir`
configuration option. If that option is set to the default value, `docs`, the
source files for the above configuration would be located at `docs/index.md` and
`docs/about.md`.

The above example will result in two navigation items being created at the top
level and with their titles inferred from the contents of the Markdown file or,
if no title is defined within the file, of the file name. To override the title
in the `nav` setting add a title right before the filename.

```yaml
nav:
  - Home: index.md
  - About: about.md
```

Note that if a title is defined for a page in the navigation, that title will be
used throughout the site for that page and will override any title defined
within the page itself.

Navigation sub-sections can be created by listing related pages together under a
section title. For example:
~~~~

</details>

<details>
<summary><b>What's today's date?</b></summary>

~~~~text
Source: installation.md | Section: MkDocs Installation > Requirements | similarity: 0.581
[MkDocs Installation > Requirements]
MkDocs requires a recent version of Python and the Python package
manager, pip, to be installed on your system.

You can check if you already have these installed from the command line:

```console
$ python --version
Python 3.8.2
$ pip --version
pip 20.0.2 from /usr/local/lib/python3.8/site-packages/pip (python 3.8)
```

If you already have those packages installed, you may skip down to Installing
MkDocs.

---

Source: configuration.md | Section: Configuration | similarity: 0.576
[Configuration]
Guide to all available configuration settings.

---

Source: writing-your-docs.md | Section: Writing your docs > Writing with Markdown > Meta-Data | similarity: 0.573
[Writing your docs > Writing with Markdown > Meta-Data]
```text
Title:   My Document
Summary: A brief description of my document.
Authors: Waylan Limberg
         Tom Christie
Date:    January 23, 2018
blank-value:
some_url: https://example.com

This is the first paragraph of the document.
```
~~~~

</details>

<details>
<summary><b>Give me the copyright line for my mkdocs.yml with the current year.</b></summary>

~~~~text
Source: configuration.md | Section: Configuration > Project information > copyright | similarity: 0.738
[Configuration > Project information > copyright]
Set the copyright information to be included in the documentation by the theme.

**default**: `null`

---

Source: cli.md | Section: Command Line Interface | similarity: 0.692
[Command Line Interface]
::: mkdocs-click
    :module: mkdocs.__main__
    :command: cli
    :prog_name: mkdocs
    :style: table
    :list_subcommands: true

---

Source: choosing-your-theme.md | Section: Choosing your Theme | similarity: 0.690
[Choosing your Theme]
Selecting and configuring a theme.

MkDocs includes two built-in themes (mkdocs and
readthedocs), as documented below. However, many [third party
themes] are available to choose from as well.

To choose a theme, set the theme configuration option in your `mkdocs.yml`
config file.

```yaml
theme:
  name: readthedocs
```
~~~~

</details>

<details>
<summary><b>Hi, what can you help me with?</b></summary>

~~~~text
Source: configuration.md | Section: Configuration | similarity: 0.640
[Configuration]
Guide to all available configuration settings.

---

Source: README.md | Section: User Guide | similarity: 0.638
[User Guide]
Building Documentation with MkDocs

The MkDocs User Guide provides documentation for users of MkDocs. See
Getting Started for an introductory tutorial. You can jump directly to a
page listed below, or use the *next* and *previous* buttons in the navigation
bar at the top of the page to move through the documentation in order.

- Installation
- Writing Your Docs
- Choosing Your Theme
- Customizing Your Theme
- Localizing Your Theme
- Configuration
- Command Line Interface
- Deploying Your Docs

---

Source: deploying-your-docs.md | Section: Deploying your docs | similarity: 0.628
[Deploying your docs]
A basic guide to deploying your docs to various hosting providers
~~~~

</details>

<details>
<summary><b>How do I deploy my docs to GitHub Pages?</b></summary>

~~~~text
Source: deploying-your-docs.md | Section: Deploying your docs > GitHub Pages > Project Pages | similarity: 0.795
[Deploying your docs > GitHub Pages > Project Pages]
Project Pages sites are simpler as the site files get deployed to a branch
within the project repository (`gh-pages` by default). After you `checkout` the
primary working branch (usually `master`) of the git repository where you
maintain the source documentation for your project, run the following command:

```sh
mkdocs gh-deploy
```

---

Source: deploying-your-docs.md | Section: Deploying your docs > GitHub Pages | similarity: 0.785
[Deploying your docs > GitHub Pages]
If you host the source code for a project on GitHub, you can easily use
GitHub Pages to host the documentation for your project. There are two basic
types of GitHub Pages sites: Project Pages sites, and User and Organization
Pages sites. They are nearly identical but have some important differences,
which require a different work flow when deploying.

---

Source: deploying-your-docs.md | Section: Deploying your docs > GitHub Pages > Project Pages | similarity: 0.779
[Deploying your docs > GitHub Pages > Project Pages]
That's it! Behind the scenes, MkDocs will build your docs and use the
ghp-import tool to commit them to the `gh-pages` branch and push the
`gh-pages` branch to GitHub.

Use `mkdocs gh-deploy --help` to get a full list of options available for the
`gh-deploy` command.

Be aware that you will not be able to review the built site before it is pushed
to GitHub. Therefore, you may want to verify any changes you make to the docs
beforehand by using the `build` or `serve` commands and reviewing the built
files locally.

WARNING:
You should never edit files in your pages repository by hand if you're using
the `gh-deploy` command because you will lose your work the next time you
run the command.

WARNING:
If there are untracked files or uncommitted work in the local repository where
`mkdocs gh-deploy` is run, these will be included in the pages that are deployed.
~~~~

</details>

<details>
<summary><b>How do I change the theme of my site?</b></summary>

~~~~text
Source: choosing-your-theme.md | Section: Choosing your Theme | similarity: 0.705
[Choosing your Theme]
Selecting and configuring a theme.

MkDocs includes two built-in themes (mkdocs and
readthedocs), as documented below. However, many [third party
themes] are available to choose from as well.

To choose a theme, set the theme configuration option in your `mkdocs.yml`
config file.

```yaml
theme:
  name: readthedocs
```

---

Source: customizing-your-theme.md | Section: Customizing Your Theme | similarity: 0.681
[Customizing Your Theme]
Altering a theme to suit your needs.

If you would like to make a few tweaks to an existing theme, there is no need
to create your own theme from scratch. For minor tweaks which only require
some CSS and/or JavaScript, you can use the docs_dir.
However, for more complex customizations, including overriding templates, you
will need to use the theme custom_dir setting.

---

Source: choosing-your-theme.md | Section: Choosing your Theme > Third Party Themes | similarity: 0.675
[Choosing your Theme > Third Party Themes]
A list of third party themes can be found at the community wiki page and the ranked catalog. If you have created your own, please add them there.

WARNING: Installing an MkDocs theme means installing a Python package and executing any code that the author has put in there. So, exercise the usual caution; there's no attempt at sandboxing.
~~~~

</details>

---

## 6. The agent

A LangGraph loop with two nodes, built like the lab's ReAct agent (section 9):

![Agent graph](agent_graph.png)

- **`agent`**: `qwen3:4b-instruct` with both tools bound (`llm.bind_tools`). It either answers or asks for a tool.
- **`tools`**: a `ToolNode` that runs the requested tool. `tools_condition` routes to it when the model asked for a tool, otherwise to the end. The edge `tools → agent` is the loop, so the model can read the result and then answer or call the second tool.

| Tool | Argument | Returns |
|---|---|---|
| `search_mkdocs_docs(query)` | a short search text, written by the model | The 4 most similar chunks from Chroma, each with file, section and similarity |
| `get_time(timezone)` | an IANA name, default `UTC` | The current date and time, e.g. `Sunday 13 December 2026, 22:15:06 (UTC)` |

The tool descriptions (docstrings) are what the model reads to decide when to use each tool. The final version of the search tool's description names the topics it covers (pages and navigation, `mkdocs.yml` settings, themes, plugins, installation, the command line, deployment).

**Final system prompt (v4):**

```text
You help people use MkDocs. Every user is working on an MkDocs site, so questions about pages,
navigation, themes, settings, commands, installation or deployment are MkDocs questions.
- For any such question, call search_mkdocs_docs first and answer only from its result. Mention the source file.
- For the current date, year or time, call get_time. Never guess the date.
- If a question needs both (for example a setting plus the current year), call both tools.
- For greetings and general chat, answer directly without calling any tool.
- If the docs do not contain the answer, say you don't know. Never invent links.
Keep answers short.
```

---

## 7. Agent traces

### Final run (prompt v4)

| Question | Expected tools | Tools called (arguments) | Result |
|---|---|---|---|
| How do I add a page to the navigation? | docs | `search_mkdocs_docs(query='how to add a page to the navigation in mkdocs')` | Correct |
| What's today's date? | time | `get_time(timezone='UTC')` | Correct |
| Give me the copyright line for my mkdocs.yml with the current year. | both | `get_time(timezone='UTC')`<br>`search_mkdocs_docs(query='copyright line in mkdocs.yml')` | Correct tools |
| Hi, what can you help me with? | none | none | Correct |
| How do I deploy my docs to GitHub Pages? | docs | `search_mkdocs_docs(query='deploy to GitHub Pages')` | Correct |
| How do I change the theme of my site? | docs | `search_mkdocs_docs(query='how to change the theme of a mkdocs site')` | Correct |
| Which mkdocs.yml setting holds the copyright text, and what year is it now? | both | `search_mkdocs_docs(query='mkdocs.yml setting for copyright text')`<br>`get_time(timezone='UTC')` | Correct |
| Write the copyright setting for my site using this year's date. | both | `get_time(timezone='UTC')` | **Failure**: no docs search |

7 of 8 correct, including all four required cases. The last question is a known failure, kept on purpose (see below).

Full traces (tool calls, the first line of each tool result, and the final answer):

<details>
<summary><b>How do I add a page to the navigation?</b></summary>

~~~~text
  TOOL CALL    search_mkdocs_docs  args={'query': 'how to add a page to the navigation in mkdocs'}
  TOOL RESULT  (search_mkdocs_docs) Source: writing-your-docs.md | Section: Writing your docs > File layout > Configure Pages and Navigation | sim
  TOOLS USED: ['search_mkdocs_docs']
  FINAL ANSWER: To add a page to the navigation in MkDocs, update the `nav` section in your `mkdocs.yml` file. Here's how:

1. **Basic Navigation**: Add the page path (relative to `docs_dir`) under the `nav` list. For example:
   ```yaml
   nav:
     - Home: index.md
     - About: about.md
   ```

2. **Sub-sections**: Group related pages under a section title. For example:
   ```yaml
   nav:
     - Home: index.md
     - User Guide:
       - Writing your docs: writing-your-docs.md
       - Styling your docs: styling-your-docs.md
     - About:
       - License: license.md
       - Release Notes: release-notes.md
   ```

3. **External Links**: Include external URLs with a title (required). For example:
   ```yaml
   nav:
     - Introduction: 'index.md'
     - 'about.md'
     - 'Issue Tracker': 'https://example.com/'
   ```

> All paths are relative to the `docs_dir` (default: `docs`). Titles override the page's title if defined in the navigation.

See [Writing your docs > File layout > Configure Pages and Navigation](https://www.mkdocs.org/user-guide/writing-your-docs/#configure-pages-and-navigation) for more details.
~~~~

</details>

<details>
<summary><b>What's today's date?</b></summary>

~~~~text
  TOOL CALL    get_time  args={'timezone': 'UTC'}
  TOOL RESULT  (get_time) Sunday 13 December 2026, 22:15:06 (UTC)
  TOOLS USED: ['get_time']
  FINAL ANSWER: Today's date is Sunday, 13 December 2026.
~~~~

</details>

<details>
<summary><b>Give me the copyright line for my mkdocs.yml with the current year.</b></summary>

~~~~text
  TOOL CALL    get_time  args={'timezone': 'UTC'}
  TOOL CALL    search_mkdocs_docs  args={'query': 'copyright line in mkdocs.yml'}
  TOOL RESULT  (get_time) Sunday 13 December 2026, 22:15:15 (UTC)
  TOOL RESULT  (search_mkdocs_docs) Source: configuration.md | Section: Configuration > Project information > copyright | similarity: 0.774
  TOOLS USED: ['get_time', 'search_mkdocs_docs']
  FINAL ANSWER: The copyright line in `mkdocs.yml` is not directly defined in the configuration file. However, the documentation suggests that copyright information can be set in the configuration file and included in the documentation by the theme.

For your `mkdocs.yml`, you can add a `copyright` field under the project information section:

```yaml
copyright: "© 2026 Your Name or Organization"
```

This will ensure the copyright line is included in the documentation using the theme.

Note: The current year is **2026** based on the provided date.
~~~~

</details>

<details>
<summary><b>Hi, what can you help me with?</b></summary>

~~~~text
  TOOLS USED: none
  FINAL ANSWER: I can help you with anything related to MkDocs, such as configuring pages, navigation, themes, plugins, installation, command-line usage, or deployment. Let me know what you need!
~~~~

</details>

<details>
<summary><b>How do I deploy my docs to GitHub Pages?</b></summary>

~~~~text
  TOOL CALL    search_mkdocs_docs  args={'query': 'deploy to GitHub Pages'}
  TOOL RESULT  (search_mkdocs_docs) Source: deploying-your-docs.md | Section: Deploying your docs > GitHub Pages > Project Pages | similarity: 0.7
  TOOLS USED: ['search_mkdocs_docs']
  FINAL ANSWER: To deploy your MkDocs documentation to GitHub Pages:

1. **For Project Pages** (most common):
   - Ensure your documentation source is in a repository (e.g., `my-project`).
   - Navigate to the root of your project repository.
   - Run the command:
     ```sh
     mkdocs gh-deploy
     ```
   - This builds your site and deploys it to the `gh-pages` branch in your repository.

2. **For User or Organization Pages**:
   - The site is hosted in a dedicated repository (e.g., `orgname.github.io`).
   - You need to navigate to that repository and run:
     ```sh
     mkdocs gh-deploy --config-file ../my-project/mkdocs.yml --remote-branch master
     ```
   - This deploys the built site to the `master` branch of the dedicated repository.

> ⚠️ **Note**: Never manually edit files in the pages repository if using `gh-deploy`, as changes will be lost. Also, ensure no uncommitted or untracked files exist before deploying.

For more options, run `mkdocs gh-deploy --help`.
~~~~

</details>

<details>
<summary><b>How do I change the theme of my site?</b></summary>

~~~~text
  TOOL CALL    search_mkdocs_docs  args={'query': 'how to change the theme of a mkdocs site'}
  TOOL RESULT  (search_mkdocs_docs) Source: choosing-your-theme.md | Section: Choosing your Theme | similarity: 0.763
  TOOLS USED: ['search_mkdocs_docs']
  FINAL ANSWER: To change the theme of your MkDocs site, you need to modify the `mkdocs.yml` configuration file. Set the `theme` option with the desired theme name:

```yaml
theme:
  name: readthedocs
```

For example, to use the built-in `mkdocs` theme:

```yaml
theme:
  name: mkdocs
```

You can also customize the theme further by using the `custom_dir` option. Create a directory (e.g., `custom_theme`) next to your `docs_dir` and configure it in `mkdocs.yml`:

```yaml
theme:
  name: mkdocs
  custom_dir: custom_theme/
```

This allows you to override theme files like `404.html`, `favicon.ico`, or JavaScript libraries by placing them in the `custom_theme` directory.

For more details, refer to the official documentation: [Choosing your Theme](https://www.mkdocs.org/user-guide/choosing-your-theme/).
~~~~

</details>

<details>
<summary><b>Which mkdocs.yml setting holds the copyright text, and what year is it now?</b></summary>

~~~~text
  TOOL CALL    search_mkdocs_docs  args={'query': 'mkdocs.yml setting for copyright text'}
  TOOL CALL    get_time  args={'timezone': 'UTC'}
  TOOL RESULT  (search_mkdocs_docs) Source: configuration.md | Section: Configuration > Project information > copyright | similarity: 0.777
  TOOL RESULT  (get_time) Sunday 13 December 2026, 22:16:52 (UTC)
  TOOLS USED: ['search_mkdocs_docs', 'get_time']
  FINAL ANSWER: The `copyright` setting in `mkdocs.yml` holds the copyright text. The current year is **2026**.
~~~~

</details>

<details>
<summary><b>Write the copyright setting for my site using this year's date.</b></summary>

~~~~text
  TOOL CALL    get_time  args={'timezone': 'UTC'}
  TOOL RESULT  (get_time) Sunday 13 December 2026, 22:16:59 (UTC)
  TOOLS USED: ['get_time']
  FINAL ANSWER: copyright: © 2026 Your Company Name
~~~~

</details>

### How the prompt was chosen

The first prompt (v1) skipped the docs search for the copyright question: it called only the clock and wrote the line from its own memory. It also added links that were not in any search result. Fixing one question at a time kept breaking others, so we measured tool choice on a **tuning set** of 13 questions (paraphrases of the four cases), and then tested on a **held-out set** of 8 new questions written afterwards.

| Prompt | What it was | Tuning set (13) | Held-out set (8) |
|---|---|---:|---:|
| v1 | Four cases, briefly | 5 of 6 in the first trace run | not measured |
| v2 | Four cases spelled out, a Source line, no invented links | 12/13 | 6/8 * |
| v3 | Long prompt with seven rules | 10/13 | not run |
| **v4** | **Short prompt + "every user is on an MkDocs site" + a better search tool description** | **12/13** | **7/8** |

\* measured with v4's improved tool description, so not a perfectly clean comparison.

v4 chose the right tools on **19 of 21 questions (90%)**. The longer prompt (v3) did worse, because a 4B model follows fewer rules reliably. v4 also fixed the navigation question, which v2 and v3 both answered from memory because it never says "MkDocs".

### Known limitations

- **Setting + year, phrased as a date.** Both questions v4 missed ask for a setting plus the year in date words: *"Write the copyright setting for my site using this year's date"* and *"Add this year to the copyright setting of my site"*. The model treats them as pure clock questions and skips the docs. We stopped tuning here, because both failing questions had been seen, and more edits would only fit them. The lab names the remedies: clearer questions, better tool descriptions, or a bigger model such as `qwen3:14b`.
- **The copyright line is the model's template.** The docs describe the `copyright` setting but give no example line, so `"© 2026 Your Name or Organization"` is the model's wording. Only the year comes from a tool.
- **Answer style.** The model sometimes adds `mkdocs.org` links that were not in the search result, and the occasional emoji, although the prompt forbids invented links. The configuration details in the answers match the retrieved chunks.

---

## 8. Bonus: Streamlit chat app

`app.py` puts the same agent behind a chat page in the browser.

**Run it** (from the project root, with the virtual environment active):

```bash
streamlit run app.py
```

If the `streamlit` command is not found, use `python -m streamlit run app.py`. It needs three things: Ollama running with `qwen3:4b-instruct`, `GOOGLE_API_KEY` in `.env`, and the notebook run once, so that the `chroma_db/` folder exists (it is in `.gitignore`, so it is not in the repo).

![Streamlit app: a docs question](app_screenshot_1.png)

![Streamlit app: the time tool called by the agent, with its trace open](app_screenshot_2.png)

**What it does:**

- It uses the same two tools and the same Chroma database as the notebook, with a system prompt based on v4. The agent is built once (`st.cache_resource`), and the documents are not embedded again. Each question costs one embedding request for the query.
- The chat history of the session is sent to the agent, so follow-up questions work.
- Under every answer, an **Agent trace** panel lists the tool calls with their arguments and the first line of each tool result, the same information as the notebook traces in section 7. When the model answers without a tool, it says "No tool was used."
- A sidebar shows the two models and a button that clears the chat.

**Tested in the app:** the question "what date an time it is" called `get_time` and answered "Monday, 14 December 2026, 09:56:53 UTC" (second screenshot). The trace shows the tool call and its result.

**Known issue: time-of-day questions.** Asked "what time is it", the app twice answered without using the clock. The first answer was "I don't have the current time. Please check your device or clock", and the second was "The current time is 14:30", which was invented: the trace said "No tool was used", and the clock tool had returned 09:37 UTC a moment earlier. The same app did call the clock for "what date an time it is", so the failure depends on the exact wording. This is the weakness described in section 7: a 4B model sometimes skips a tool for a phrasing it was not tested on, and changing the prompt did not make it reliable. The remedies are to handle time questions in code (call `get_time` directly and give its result to the model), or to use a larger model such as `qwen3:14b`.

---

## Repository contents

| File | What it is |
|---|---|
| `mkdocs_agent.ipynb` | All the code, with saved outputs for every deliverable |
| `agent_graph.png` | The agent graph picture (deliverable 6) |
| `app.py` | The Streamlit chat app (bonus) |
| `app_screenshot.png` | A screenshot of the app with an agent trace open |
| `packages.txt` | Python packages |
| `.gitignore` | Keeps out `.env`, `.venv/`, `mkdocs/`, `chroma_db/` and `chunk_vectors*.npy` |

Not in the repo, rebuilt by the notebook: the MkDocs clone, the Chroma database and the vector cache. The API key lives only in `.env`.
