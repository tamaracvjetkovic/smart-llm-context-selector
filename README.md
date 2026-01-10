# Graph-Based Context Optimization for LLMs 🧠

### High Performance Computing (HPC) Project

**Optimizing LLM Context Windows using Parallel Graph Algorithms in Rust**

---

## 0. Domain: AI & Software Engineering

### 0.1. Context: The "Blind" AI Problem
Large Language Models (LLMs) like GPT-4 or Claude are now standard tools in modern IDEs
(e.g., JetBrains AI Assistant, GitHub Copilot). However, they have a fundamental physical limit: the **Context Window**.
You cannot send the entire codebase (which might be 20GB or more) to the model.
There is a strict "budget" (e.g., 4000, 8000 tokens, or similar).

### 0.2. The Problem: Hallucinations and Shallow Context
Current tools often use **"Naive Context"** - they simply grab the 50 lines of code above and below your cursor (or similar approaches).
*   **The Issue:** Code is deeply interconnected. For example, if we look at a function `calculateTax()`,
                   the logic might be simple, but it could rely on a constant `TAX_RATE` defined in a config file 10 folders away.
*   **The Consequence:** Without visibility into this file, the AI may **hallucinate** the missing parameters 
                         or ignore them completely, even if they could be a significant part of the logic.

### 0.3. Methodology: Graph Theory & Optimization
To fix this, we can treat the codebase as a **Directed Graph** (Nodes = Functions/Classes, Edges = Calls/Inheritance).
*   **The HPC Challenge:** Traversing a graph of 100,000+ nodes to find the most relevant dependencies takes time.
                           Doing this in **< 100ms** (so the user doesn't wait) requires **High-Performance Computing (HPC)** 
                           techniques and mass parallelism.

---

## 1. Introduction and Problem Definition (HPC Topic)
The goal of this project is to create a "Smart Context Selector" that would analyze pre-calculated
code ranges to filter and prioritize the most relevant segments. This would ensure the
AI model receives the optimal context required to generate accurate and meaningful answers.

Since this involves traversing graphs with potentially hundreds of thousands of nodes 
(functions, classes, files) in real-time, it presents a significant performance challenge.
Due to that, this project naturally falls into the **High-Performance Computing (HPC)** category of the course.

### 1.1. Parallelization Strategy
The core algorithm involves iterative graph traversal.

To make the graph traversal fast enough for a real-time tool (under 100ms),
I will use **Data Parallelism**. The core idea is to use the `Rayon` library to split 
the graph nodes into chunks and process them simultaneously across all available CPU cores.
This would allow me to demonstrate the performance difference between a standard sequential
approach and a parallelized solution.

---

## 2. Solution Architecture
The project is split into a **Data Generator (Python)** for data preparation
and the main application **Optimization Engine (Rust)**.

### 2.1. Python Implementation (Baseline & Generator)
*   **Role:** Responsible for data preparation and establishing a performance baseline.
*   **Data Generator:** Python will be used to parse the source code directory and extract the dependency
                        graph (where Nodes = functions/files and Edges = calls/dependencies).
                        This generates a standardized JSON input file for the Rust engine, allowing the
                        project to focus on the graph processing algorithms rather than parsing logic.
*   **Benchmark (Baseline):** A sequential implementation of the algorithm will be written using the `networkx` library.
                              This serves as a performance baseline to quantify the speedup achieved by the parallel Rust implementation.

### 2.2. Rust Implementation (The HPC Engine)
This is the core of the project where the high-performance logic resides.
*   **Sequential Version:** A standard, single-threaded version of the graph traversal (using Personalized PageRank or BFS)
                            to serve as a baseline for measuring how much speedup the parallel version achieves. 
*   **Parallel Version:** Uses the `Rayon` library to parallelize the graph processing. 
                          The nodes are split into smaller groups and processed at the same time across
                          multiple CPU threads to make the calculation as fast as possible.
*   **Knapsack Solver:** After ranking the nodes by importance, a Greedy algorithm is used to pick the highest-scoring
                         code snippets until the context window (e.g., 4000 tokens) is full.
*   **Data Structure:** To ensure maximum speed, the graph will be stored using Compressed Sparse Row (CSR)
                        or a simple list format. This packs the data tightly in memory,
                        allowing the CPU to read it much faster than using some complex objects.

---

## 3. Scaling Experiments

To demonstrate the efficiency of the Rust engine, I will run three specific types of performance tests.

### 3.1. Strong Scaling (Amdahl’s Law)
*   **Setup:** I will take a fixed-size graph (e.g., a synthetic graph with 50,000 nodes).
*   **Action:** I will run the algorithm multiple times, doubling the number of threads each time
                (1, 2, 4, 8, etc.) up to the limit of my machine.
*   **Goal:** To see how much faster the program becomes as we add more CPU power.
              Ideally, with 4 cores, it should be nearly 4x faster, but I will measure
              where it starts to slow down due to synchronization overhead.

### 3.2. Weak Scaling (Gustafson’s Law)
*   **Setup:** Instead of a fixed graph, I will increase the problem size as I add more threads.
               (e.g., if 1 thread processes 10k nodes, 4 threads will process 40k nodes).
*   **Goal:** To prove that by adding more hardware resources, the system can handle significantly
              larger codebases without taking more time to finish.

### 3.3. Rust vs. Python
A direct comparison of execution time. I expect Rust to be at least **10-50x faster** than the Python
implementation due to compilation and memory optimizations.

---

## 4. Visualization

Results will be exported to CSV and visualized using graphs (most likely using the Rust `Plotters` library):
1.  **Speedup Curve:** Actual speedup vs. Ideal linear speedup.
2.  **Execution Time:** Rust Parallel vs. Rust Sequential vs. Python.
3.  **Context Density:** A visual representation of which nodes were selected by
                         the algorithm compared to a naive "nearest neighbors" selection.

---

## ⚠️ Note on Bachelor's Thesis & Internship Context

This project is heavily inspired by my current **Software Engineering Internship at JetBrains**,
specifically within the **AI Assistant - Code Completion** team.

*   **The Vision:** While this repository would contain the standalone "HPC Engine" (for the course grade),
                    my goal for my Bachelor's Thesis would be to integrate this engine into the real-world IDE environment.
*   **The Thesis Plan:**
    *   **Integration:** I plan to connect this Rust engine to the IntelliJ Platform. The IDE (Kotlin)
                         will handle the UI and identification of candidate code ranges, while the Rust program will act
                         as a background process to calculate the heavy graph math.
    *   **The "Gold Question ⭐":** Another interesting thing to note - I want to research **Optimal Traversal Depth**. How deep do we need to
                                    look in the call graph (1, 5, or 10 layers?) to stop AI hallucinations, specifically in clean-code
                                    architectures? This is a really important question, and could be a great candidate for deeper research.
                                    If there is really a "gold standard" answer, it could greatly improve the current approaches.
*   **Scope Flexibility:**
    *   *Scenario A:* If approved, I will test this on internal JetBrains codebases. If the initial
                      experiments show promising results, we can conduct an A/B test to compare it
                      against the current production logic.
    *   *Scenario B:* If the proposal is not approved, or I do not have access to the codebase by the time of my thesis,
                      I will probably build a standalone prototype for IntelliJ Community Edition (Open Source)
                      and use some open-source projects (like OkHttp) as the data for my experiments.

> **Disclaimer:** The specific algorithms (Personalized PageRank) are a starting hypothesis.
> Depending on the experimental results during the thesis phase, I might adapt the approach,
> algorithms, or data structures if alternative methods prove to provide better context or performance.
> 
> **‼️ The code in this repo would represent the optimization engine, and would not contain any internal JetBrains source code**.

---

**Student:** Tamara Cvjetković, **Index:** SV48/2022
