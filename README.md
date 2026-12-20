![C](https://img.shields.io/badge/C-C99-blue)
![POSIX Threads](https://img.shields.io/badge/Concurrency-pthreads-orange)
![Sockets](https://img.shields.io/badge/Network-TCP%20Sockets-green)
![k-NN](https://img.shields.io/badge/Algorithm-k--NN-purple)
![Git](https://img.shields.io/badge/VersionControl-Git-darkgreen)

# Diabetes Probability Prediction Server

This project is a **multi-threaded k-Nearest Neighbors (k-NN) diabetes prediction server** developed for the **CME3205 Operating Systems course (Fall 2026-2027)**.

The server loads the Pima Indians Diabetes dataset, normalizes it in parallel, evaluates the model with **10-fold cross validation**, and then accepts **telnet clients over TCP** to predict the diabetes probability of a new patient.

Every heavy step of the pipeline runs on its own threads: one thread per attribute column for normalization, one thread per fold for cross validation, and one thread per connected client. The whole program is a single C file and uses only the standard C library, POSIX threads and sockets.

---

# Features

- Check and load **diabetes.csv**, parsing columns generically from the header
- Fix broken **DiabetesPedigreeFunction** values (e.g. `627` → `0.627`) while loading
- **Min-max normalization** with one thread per attribute column
- Save the normalized dataset as **diabetes_normalized.csv**
- **10-fold cross validation** (k = 5) with one thread per fold
- Shared results protected with **mutexes**
- **TCP server** on port **60000**, one thread per telnet client
- Input validation (empty, non-numeric and out-of-range values are rejected)
- Parallel **Euclidean distance** calculation for each prediction
- Own **merge sort** and square root (no math or ML libraries)
- Clean shutdown with **Ctrl+C** (threads joined, memory freed)

---

# Pipeline

The server works in the following stages:

- **Dataset Check** → Verifies that `diabetes.csv` exists and reads the header and records
- **Preprocessing** → Each attribute column is min-max normalized by its own thread; `xmin` and `xmax` are stored for later
- **Cross Validation** → The data is split into 10 contiguous folds; each fold thread tests its part against the rest with k = 5
- **Classification Rule** → A sample is classified as diabetic if at least 50% of its k nearest neighbors are diabetic
- **Prediction Server** → The client enters k and 8 raw attribute values; the server normalizes them, finds the k nearest records and returns `diabetic neighbors / k` as the probability

The target column `Outcome` (0/1) is categorical and is not normalized.

---

# Technologies Used

- C
- POSIX Threads (pthreads, mutexes)
- TCP Sockets
- Linux (Debian)
- Git Version Control

---

# Example Execution

## Server output:
```
[OK] 768 records, 9 columns loaded.
[SERVER] Spawning 8 attribute normalization threads...
[Thread 1] Glucose                  : min=0.00, max=199.00 -> Normalized.
...
[SERVER] Normalized dataset is saved as "diabetes_normalized.csv".
[SERVER] Starting 10-Fold Cross Validation (k=5) with 10 threads...
[Fold Thread 1] Testing samples [77..153] -> Accuracy: 85.71% (66/77 correct)
...
[SERVER] 10-Fold Cross Validation Completed. Overall Accuracy: 74.48%
[SERVER] Listening on port 60000... Waiting for telnet client...
```

## Client session (telnet):
- k = 5
- Pregnancies = 6, Glucose = 148, BloodPressure = 72, SkinThickness = 35
- Insulin = 0, BMI = 33.6, DiabetesPedigreeFunction = 0.627, Age = 50

## Output example:
```
Top 5 Nearest Neighbors:
 #1 Distance: 0.0000 | Outcome: 1 (Diabetic)
 #2 Distance: 0.1624 | Outcome: 1 (Diabetic)
 #3 Distance: 0.1775 | Outcome: 1 (Diabetic)
 #4 Distance: 0.1940 | Outcome: 1 (Diabetic)
 #5 Distance: 0.2330 | Outcome: 0 (Non-Diabetic)

DIABETES PREDICTION RESULTS:
Diabetic Neighbors: 4 / 5
Calculated Diabetes Probability: 80.00%
```

---

# How to Run

1. Clone the repository
```bash
git clone https://github.com/ghaozy/diabetes-knn-server.git
cd diabetes-knn-server
```
2. Compile the program
```bash
gcc diabetes_server.c -o diabetes_server -pthread -lm
```
3. Start the server (keep `diabetes.csv` in the same folder)
```bash
./diabetes_server
```
4. Connect from a second terminal
```bash
telnet localhost 60000
```
5. Stop the server with **Ctrl+C**

---

# Results

| Metric | Value |
|---|---|
| Records | 768 |
| Input attributes | 8 |
| Folds | 10 |
| k (cross validation) | 5 |
| **Overall accuracy** | **74.48%** |

---

# Course Information

**Course:** CME3205 – Operating Systems

**Semester:** Fall 2026-2027
