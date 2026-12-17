# CHAPTER FOUR
# ANALYSIS AND DESIGN

## 4.1 Introduction

System analysis and design is the process of examining a problem and its
existing environment, identifying what users need, and specifying how a
proposed information system will meet those needs. Analysis describes the
problem, users, information flows, processes and requirements. Design turns
those findings into a technical plan for the system's components, data,
interfaces and interactions.

This chapter presents the analysis and design of the Vet AI Tutor, a local
retrieval-augmented study assistant for veterinary students. A student submits
a veterinary question through a browser interface. The system searches reviewed
course material in a local knowledge index and uses a locally hosted language
model to generate a concise response with citations to retrieved passages.
Supporting tools allow a maintainer to review source documents, build and
evaluate the knowledge index, and prepare quiz questions and knowledge updates.

The design is based on the implemented application: a browser chat interface,
a FastAPI service, a Chroma vector index, a local Ollama language model and a
Streamlit maintainer dashboard. The system is intended to assist learning; its
generated answers are not a substitute for professional veterinary advice and
must be checked against their cited sources.

## 4.2 Requirements Analysis

Requirements analysis identifies the services the system must provide and the
quality attributes it must maintain. The requirements below reflect the
implemented system and its intended use by students and maintainers.

### 4.2.1 Functional Requirements

Functional requirements describe what the system must do.

| ID | Requirement | Primary user |
|---|---|---|
| FR1 | Accept a veterinary question through the student interface and validate the request before processing it. | Student |
| FR2 | Retrieve relevant passages from the approved local knowledge index using semantic and keyword search. | System |
| FR3 | Generate a concise answer grounded in the retrieved passages and attach source citations. | System |
| FR4 | Return an explicit not-found response when the knowledge base does not contain sufficient information. | System |
| FR5 | Stream answers to the browser and display the supporting source details. | Student |
| FR6 | Preserve short-term conversational context for follow-up questions and allow the student to clear the conversation. | Student |
| FR7 | Allow maintainers to upload or inspect source documents, edit bibliographic metadata, and approve or return sources for correction. | Maintainer |
| FR8 | Extract text from supported documents, identify scanned or unreadable files, and support OCR for eligible scans. | Maintainer |
| FR9 | Build or rebuild the local index from approved sources and report indexing outcomes. | Maintainer |
| FR10 | Evaluate retrieval and answer quality and display evaluation results over time. | Maintainer |
| FR11 | Generate quiz drafts from source passages, review or correct them, and publish approved questions to a quiz bank. | Maintainer |
| FR12 | Serve published quiz questions and grade selected answers on the server. | Student |
| FR13 | Prepare and apply knowledge updates with validation and signature checks. | Maintainer |
| FR14 | Report service health and return structured errors when the service is unavailable or a request is invalid. | Student / Maintainer |

Quiz generation and delivery are implemented, but the inspected project data
does not currently contain a published quiz bank. Therefore, the student quiz
flow requires questions to be generated, reviewed and published before it can
be demonstrated with populated questions.

The knowledge-update workflow is also implemented, but signing keys and
published patches were not present in the inspected workspace. Signed update
demonstrations therefore require the maintainer to configure the signing
material first.

### 4.2.2 Non-functional Requirements

Non-functional requirements describe how well the system should operate.

| Attribute | Requirement and design response |
|---|---|
| Security and privacy | Run the student service locally by default, avoid sending study questions to a hosted model, validate requests, rate-limit question endpoints and require an administrator token for protected maintenance endpoints. Knowledge updates are verified before application. |
| Reliability | Report unavailable services explicitly; retain index backups; build a replacement index before swapping it into service; refuse an empty replacement index. |
| Usability | Provide a browser-based chat for students and a separate dashboard for maintainers. Show citations, source status, job progress and validation errors in context. |
| Performance | Stream generated answers; reuse cached embeddings and repeated query results; use settings suited to local CPU hardware. Performance is hardware-dependent, and the measured benchmark below should not be interpreted as a universal response-time guarantee. |
| Maintainability | Separate the API, tutoring and retrieval logic, document ingestion, configuration, dashboard and evaluation tools into distinct modules. Keep settings centrally configurable. |
| Scalability | Allow the index and candidate set to grow without requiring a relational database. Index building and embedding remain resource-intensive; local hardware and storage constrain practical scale. |
| Availability | Operate the student runtime offline when the required local model and index are installed. Provide health information when initialization fails. |
| Integrity and traceability | Keep source provenance with indexed material, label retrieved passages for citation, and verify signed knowledge updates before installation. |
| Compatibility | Load supported PDF, DOCX, presentation, CSV and text documents, with conversion or OCR support for specific legacy and scanned files. |

## 4.3 Data Analysis

Data analysis examines the information collected during fact-finding and
determines what it implies for system requirements and design. Chapter Three
should identify the fact-finding methods used. The project workspace inspected
for this chapter contains system documents, source-catalog and index
information, and technical evaluation artifacts; it does not contain completed
questionnaires, interview transcripts or observation records. Consequently,
the tables and chart below report verified system and evaluation data, not
survey responses. If questionnaires or interviews were used in Chapter Three,
their actual response totals and analysis must be inserted here before
submission.

### 4.3.1 Analysis of the Existing Knowledge Resources

The knowledge base is assembled from veterinary learning resources. Sources
are catalogued and reviewed before they are indexed. Each approved document is
read, split into overlapping text chunks, converted into embeddings and stored
in the active vector index. This design makes source approval and provenance
important: inappropriate, incomplete or incorrectly attributed documents
could affect the answers returned to students.

The following inventory reflects the project workspace's documented state on
24 November 2026.

| Data item | Observed value | Implication |
|---|---:|---|
| Files in the raw-notes collection | 465 | The collection includes files that may not be readable, approved or indexed. |
| Entries in the source catalog | 461 | Source metadata and approval status must be managed separately from the raw files. |
| Chunks in the active Chroma index | 30,734 | Retrieval operates over extracted chunks rather than entire source files. |
| Chunk size and overlap | 600 and 100 characters | Overlap preserves some context at chunk boundaries. |
| Published quiz questions | 0 | A populated quiz bank must be prepared before demonstrating student quiz delivery. |
| Signing keys and published patches | None present | Configure signing keys and create a patch before demonstrating signed updates. |

The counts describe the inspected development workspace, not a guarantee that
every file in the raw collection is approved or represented in the active
index.

### 4.3.2 Technical Evaluation Data

The project includes a ten-question answer benchmark. The documented run
reported the following outcomes:

| Outcome | Number of questions | Share of this run |
|---|---:|---:|
| Correct | 1 | 10% |
| Partially correct | 2 | 20% |
| Incorrect | 7 | 70% |
| **Total** | **10** | **100%** |

**Figure 4.1: Outcomes in the documented ten-question benchmark**

```text
Correct          1 (10%)  #
Partially correct 2 (20%) ##
Incorrect        7 (70%)  #######
                           Each # represents one question
```

Additional measures from the same run are shown below.

| Evaluation measure | Result | Interpretation |
|---|---:|---|
| Average combined score | 0.4899 | Aggregate benchmark score for this run. |
| Average semantic similarity | 0.7248 | Answers were semantically similar to reference answers on average. |
| Average keyword F1 | 0.1373 | Answers often omitted terms present in the reference answers. |
| Mean key-term recall | 0.4647 | Less than half of expected key terms appeared on average. |
| Mean grounding | 0.832 | Many answer terms were supported by retrieved context, though this does not prove factual correctness. |
| Citation rate | 1.0 | Every answer in the run included at least one citation. |
| Answers with invalid citations | 0 | No answer cited a passage absent from its retrieved set in this run. |
| Average time per question | 48.91 seconds | Measured on the documented CPU-only laptop; results depend on hardware and model. |

These results must be interpreted cautiously. The evaluation set has 50
questions, but the project records that none has a reviewed source label.
Without reviewed source and page references, retrieval quality and the
benchmark's correctness classifications are not sufficiently grounded to
present the 10% figure as the overall accuracy of the system. The results are
best used to identify areas for further testing: answer coverage and expected
terminology need attention, and the evaluation questions need reviewed source
labels. Citation presence is encouraging, but a citation alone does not
establish that an answer is correct.

### 4.3.3 Implications for the Proposed System

The analysis indicates that the system needs to preserve source metadata during
document processing, distinguish approved sources from drafts, and make cited
passages visible to students. It also needs evaluation tools that show both
retrieval and answer-quality measures, with their sample size and limitations.
The difference between the size of the raw collection and the active index
supports a dry-run and reporting function before a full rebuild. Finally, the
absence of a published quiz bank means the quiz authoring workflow must include
human review rather than assuming generated questions are ready for students.

If questionnaires were used, include a real response summary here in addition
to the technical data above. For example:

| Questionnaire item or theme | Response options / theme | Frequency | Percentage |
|---|---|---:|---:|
| *Insert the actual question or theme from Chapter Three* | *Insert actual response category* | *n* | *n/N x 100* |

Do not complete this table with estimated or illustrative responses. If a
questionnaire was administered, attach a representative completed copy in the
appendices and reference it here.

## 4.4 System Analysis

System analysis is the systematic study of a system's users, inputs, outputs,
processes, data and operating environment. It translates the findings from
requirements and data analysis into a clear description of what the system
does, who interacts with it and how information moves through it.

### 4.4.1 System Actors and Use Cases

The primary actors are the student and the maintainer. The local language model
and knowledge index are supporting systems used by the application.

| Actor | Main use cases |
|---|---|
| Student | Ask a question; view a streamed answer and citations; ask a follow-up; clear the conversation; take a quiz when published questions are available. |
| Maintainer | Review source metadata; approve sources; inspect extracted text; run OCR; rebuild the index; evaluate retrieval and answers; review and publish quiz questions; prepare or apply a knowledge update. |
| Local model and index | Generate embeddings; retrieve relevant passages; generate answers; supply the source material used in citations. |

**Figure 4.2: Use-case overview**

```mermaid
flowchart LR
    Student([Student])
    Maintainer([Maintainer])
    Tutor((Ask veterinary question))
    Citations((Review cited sources))
    Followup((Ask follow-up))
    Quiz((Take published quiz))
    Review((Review source documents))
    Index((Build knowledge index))
    Evaluate((Evaluate system))
    Publish((Review and publish quiz))
    Update((Prepare knowledge update))

    Student --> Tutor
    Student --> Citations
    Student --> Followup
    Student --> Quiz
    Maintainer --> Review
    Maintainer --> Index
    Maintainer --> Evaluate
    Maintainer --> Publish
    Maintainer --> Update
```

### 4.4.2 Process Modelling

#### Context diagram

The context diagram treats Vet AI Tutor as one system and shows its exchanges
with external actors and supporting services.

```text
                    Question, follow-up, quiz choice
    +---------+  -------------------------------------->  +------------------+
    | Student |  <--------------------------------------  |                  |
    +---------+      Answer, citations, quiz feedback     |  VET AI TUTOR    |
                                                         |                  |
    +-----------+  Source files, approvals, settings     |                  |
    | Maintainer|  ------------------------------------>  |                  |
    +-----------+  <------------------------------------  +------------------+
                     Reports, index status, evaluations
                                                                  |
                                      Prompt / local inference     |
                                                                  v
                                                         +------------------+
                                                         | Local Ollama LLM |
                                                         +------------------+

                         Read / retrieve passages
    +------------------+  <---------------------------->  Vet AI Tutor
    | Local knowledge  |
    | index and source |
    | metadata         |
    +------------------+
```

#### Level 1 data-flow diagram

The question-answer process is divided into request handling, retrieval,
generation and response delivery. A separate maintainer process prepares and
updates the knowledge resources.

```text
Student
  |
  | question + session identifier
  v
(1. Validate request and load session context)
  |
  | prepared query
  v
(2. Retrieve and rank passages) <----> [D1: Local vector index]
  |                                  <----> [D2: Keyword index]
  | selected passages
  v
(3. Build grounded prompt and generate answer) <----> [E1: Local language model]
  |
  | answer + source metadata
  v
(4. Stream response and citations)
  |
  v
Student

Maintainer --> (5. Review and approve sources) --> [D3: Source catalog / raw files]
Maintainer --> (6. Extract, chunk and index approved content) --> [D1: Local vector index]
Maintainer --> (7. Run evaluation) --> [D4: Evaluation questions and results]
```

#### Student question flow

1. The student submits a question in the browser.
2. The API validates the question and session identifier and checks the
   per-client request limit.
3. If the question is a short follow-up, the tutor uses the prior turn to
   enrich the retrieval query.
4. Vector and keyword search retrieve candidate passages. Reciprocal Rank
   Fusion combines the ranked results, and the top passages are selected.
5. The tutor labels passages and supplies them to the local model with
   instructions to answer from the supplied context and cite its sources.
6. The API streams the answer and source details to the browser.
7. The student can inspect the citations, ask another question or clear the
   conversation.

### 4.4.3 Data Modelling

The application does not use a conventional relational database for its core
knowledge. Source documents, catalog entries, the vector index, quiz data and
evaluation results are stored in files and index artifacts. The following
entity-relationship diagram is therefore a **logical model** of the
information, not a claim that the system creates SQL tables.

**Figure 4.3: Logical entity-relationship model**

```mermaid
erDiagram
    SOURCE ||--o{ CHUNK : produces
    SESSION ||--o{ QUESTION : contains
    QUESTION ||--o{ CITATION : returns
    CHUNK ||--o{ CITATION : supports
    SOURCE ||--o{ QUIZ_QUESTION : supports
    EVALUATION_RUN ||--o{ EVALUATION_RESULT : records
    QUESTION ||--o{ EVALUATION_RESULT : evaluates

    SOURCE {
        string source_id
        string file_path
        string source_title
        string author
        string journal
        string publication_year
        string source_url
        string source_tier
        string approval_status
    }
    CHUNK {
        string chunk_id
        string source_id
        string text
        int page_or_slide
        vector embedding
    }
    SESSION {
        string session_id
        datetime last_activity
    }
    QUESTION {
        string question_id
        string session_id
        string question_text
        string answer_text
        datetime created_at
    }
    CITATION {
        string citation_id
        string question_id
        string chunk_id
        string label
    }
    QUIZ_QUESTION {
        string quiz_id
        string source_id
        string question_text
        string options
        string correct_answer
        string explanation
    }
    EVALUATION_RUN {
        string run_id
        datetime run_time
        string retrieval_mode
        int sample_size
    }
    EVALUATION_RESULT {
        string result_id
        string run_id
        string question_id
        float score
    }
```

### 4.4.4 Data Dictionary

| Data entity | Important fields | Purpose |
|---|---|---|
| Source | File key/path, title, author, journal or course, publication year, URL, source tier, approval status | Identifies a document and records the provenance used during review and ingestion. |
| Chunk | Chunk identifier, text, source metadata, page or slide, embedding | Stores a searchable portion of an approved source and preserves enough metadata to display citations. |
| Session | Session identifier, recent turns, last activity | Maintains temporary conversation context for follow-up questions. Session history is held in memory and expires after inactivity. |
| Question and answer | Original question, generated answer, request/session identifiers | Represents a student interaction. The tutor may enrich a follow-up query for retrieval while retaining the original question in the conversation. |
| Citation | Passage label, source and page/slide details | Connects an answer to the retrieved evidence shown to the student. |
| Quiz question | Source passage, question text, four options, correct option, explanation, review status | Supports draft review, publication and server-side grading. The inspected workspace has no published bank. |
| Evaluation run/result | Run time, search mode, sample size, retrieval or answer metrics | Supports quality analysis and comparison of evaluation runs. |

## 4.5 System Design

System design specifies the system architecture, modules, data stores and
interfaces that implement the requirements. Vet AI Tutor separates the student
runtime from the maintainer tools so that students use the tutor while
maintainers manage content and evaluation.

### 4.5.1 Architectural Design

The student-facing browser communicates with a FastAPI service. The service
uses the tutoring module to retrieve evidence from the local index and call the
locally hosted language model. The Streamlit dashboard is a separate
maintainer-facing application that manages source review, indexing, quizzes,
evaluation and release tasks.

```text
STUDENT RUNTIME
+-------------------+   HTTP / Server-Sent Events   +--------------------+
| Browser chat UI   | <----------------------------> | FastAPI application|
+-------------------+                                +---------+----------+
                                                               |
                                       +-----------------------+------------------+
                                       |                                          |
                                       v                                          v
                              +------------------+                      +------------------+
                              | Tutor / retrieval| <------------------> | Chroma index     |
                              +--------+---------+                      +------------------+
                                       |
                                       v
                              +------------------+
                              | Local Ollama LLM |
                              +------------------+

MAINTAINER WORKFLOW
+---------------------+      +---------------------------------------------+
| Streamlit dashboard | ---> | Source review, ingestion, evaluation, quiz  |
+---------------------+      | preparation and knowledge release tools    |
                             +---------------------------------------------+
```

The core retrieval process uses vector similarity and BM25 keyword search.
Reciprocal Rank Fusion combines the result lists, and the top five passages are
normally provided to the model. The model is instructed to answer only from
those passages, cite them and say when the knowledge base does not contain the
answer. The browser receives the answer as a stream with source metadata.

### 4.5.2 Component Design and Sample Interfaces

The following interface sketches are illustrative representations of the
implemented browser and dashboard functions. They are not screenshots.

#### Component 1: Student question-and-answer interface

This is the principal student component. It accepts a veterinary question,
streams the response and displays citations.

```text
+-----------------------------------------------------------------------+
| Vet AI Tutor                                      [Quiz] [Clear chat]  |
| ● Connected                                                           |
+-----------------------------------------------------------------------+
|                                                                       |
|  Student: What are the common clinical signs of mastitis?             |
|                                                                       |
|  Tutor: The signs may include ... [S1] [S2]                           |
|  Sources:                                                            |
|   [S1] Source title, author, year, page 4                             |
|   [S2] Source title, page 12                                          |
|                                                                       |
+-----------------------------------------------------------------------+
| Ask a veterinary question...                              [Send]      |
+-----------------------------------------------------------------------+
```

**Inputs:** question text and conversation session.
**Processing:** request validation, context enrichment when appropriate,
hybrid retrieval and local answer generation.
**Outputs:** streamed answer, citation labels and source details.
**User action:** inspect sources, ask a follow-up, launch a quiz or clear the
conversation.

#### Component 2: Source review interface

The source-management component allows a maintainer to inspect document
metadata, filter records and approve sources only after required fields pass
validation.

```text
+-----------------------------------------------------------------------+
| Sources                                                               |
| View: [Drafts] [Approved]    Course: [All courses v]   Search: [____] |
|                                                                       |
| File           Title             Author        Year  Tier    Status   |
| lecture.pdf    [editable...]     [editable]    2024  tier_1  Ready    |
| slides.pptx    [editable...]     [editable]    2023  tier_2  Missing  |
|                                                                       |
| [Save edited rows]                     [Approve ready sources]        |
|                                                                       |
| Preview extracted text: Choose file [lecture.pdf v]                   |
| Pages/slides: 18   With text: 17   Empty: 1                           |
+-----------------------------------------------------------------------+
```

**Inputs:** source files, metadata edits and approval decisions.
**Processing:** document checks, metadata validation and source-catalog updates.
**Outputs:** approved sources for indexing, rejected records with reasons and
an extracted-text preview.
**User action:** review and edit metadata, save changes, then approve eligible
sources.

#### Component 3: Index management interface

The index page supports a dry run, a full rebuild and OCR. It displays the
current index statistics and the most recent processing report.

```text
+-----------------------------------------------------------------------+
| Index                                                                 |
| Chunks: 30,734   Index size: [current]   Embedding model: nomic-embed  |
|                                                                       |
| [Dry run]  [ ] I understand a first full rebuild takes hours          |
|                                      [Rebuild index]                  |
|                                                                       |
| Last report                                                          |
| Indexed files: [n]   Not approved: [n]   Unreadable: [n]              |
| Need OCR: [n]        No text: [n]                                     |
|                                                                       |
| Scanned PDFs: [Tesseract status]            [Run OCR]                 |
+-----------------------------------------------------------------------+
```

**Inputs:** approved source catalog, raw documents and optional OCR choice.
**Processing:** extract text, check readiness, split into overlapping chunks,
reuse cached embeddings when possible and build the new index.
**Outputs:** index statistics, readiness information and a rebuild report
listing unreadable, unapproved, scanned or empty files.
**User action:** inspect the dry-run report and address problems before a full
rebuild.

#### Component 4: Evaluation interface

The evaluation page lets a maintainer run retrieval and answer benchmarks and
review measures over time.

```text
+-----------------------------------------------------------------------+
| Evaluation                                                            |
| Evaluation questions: [n]   With reviewed source: [n]   Missed: [n]   |
|                                                                       |
| Retrieval                         Answers                              |
| Search: [hybrid v]                Questions: [10]                     |
| k: [5]                            [ ] Add RAGAS scores                 |
| [Evaluate retrieval]              [Run benchmark]                     |
|                                                                       |
| Retrieval over time: Recall@k / MRR                                   |
| Answer quality: grounding / key-term recall / citations               |
+-----------------------------------------------------------------------+
```

**Inputs:** evaluation questions, search configuration and optional answer
quality settings.
**Processing:** compare retrieved sources against reviewed labels and measure
answer quality, citation behavior and timing.
**Outputs:** run summaries and historical charts. Results must include the
sample size and limitations when reported.

### 4.5.3 Component Summary

| Component | Main input | Main output | Demonstration status |
|---|---|---|---|
| Student Q&A | Student question | Streamed grounded answer and citations | Demonstrate with the service and index running. |
| Source review | Documents and metadata | Reviewed source catalog | Demonstrate using records in the maintainer dashboard. |
| Index management | Approved documents | Searchable index and processing report | Demonstrate a dry run; a full rebuild may be too long for a presentation. |
| Evaluation | QA questions and configuration | Retrieval and answer metrics | Demonstrate using a saved run or a small evaluation. |
| Quiz | Published quiz bank and student choices | Questions, grading and feedback | Prepare and publish quiz questions first; the inspected workspace has no published bank. |

These interfaces provide more than three functional components for
demonstration without relying on the login interface. For a live presentation,
the student Q&A, source review and evaluation dashboard are suitable. The index
page can also be shown with a dry run. The quiz should only be demonstrated
after a reviewed quiz bank has been published.

## Chapter Summary

This chapter analysed the requirements, knowledge resources, processes and
logical data entities of Vet AI Tutor and presented its architectural and
interface design. The system retrieves veterinary learning material from a
reviewed local index, generates cited answers using a local model and provides
maintainer tools for source review, indexing and evaluation. The inspected
evaluation suggests that citation handling is promising, while answer coverage
and evaluation ground truth require improvement. No primary questionnaire
results were available in the project workspace; actual findings from Chapter
Three must be added if questionnaires or interviews were used.
