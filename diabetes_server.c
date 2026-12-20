//diabetes probability prediction server (multi-threaded k-nn)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <errno.h>
#include <float.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/socket.h>
#include <arpa/inet.h>

//tcp port for telnet (the next ports are tried if it is busy)
int PORT_NUMBER = 60000;

//max number of csv records
int MAX_SAMPLES = 10000;

//mx number of input columns
int MAX_FEATURES = 100;

//max length of a csv token or a user input
int STRING_BUFFER_LIMIT = 100;

//max number of normalization threads
int PREPROC_THREAD_LIMIT = 128;

//number of folds (and fold threads)
int CV_FOLDS = 10;

#define DATASET_FILE_NAME     "diabetes.csv"
#define NORMALIZED_FILE_NAME  "diabetes_normalized.csv"

//some extra settings
int DEFAULT_K = 5;
int DISTANCE_THREAD_COUNT = 4;
int PORT_RETRY_LIMIT = 10;
int LISTEN_BACKLOG = 5;
int MAX_PRINTED_NEIGHBORS = 20;

typedef struct
{
    double distance;
    int outcome;
    int index;
} Neighbor;

typedef struct
{
    int thread_id;
    int thread_count;
} NormalizationTask;

typedef struct
{
    int fold_id;
    int test_start;
    int test_end;
    int k;
} FoldTask;

typedef struct
{
    int worker_id;
    int client_id;
    int start;
    int end;
    const double *query;
    Neighbor *neighbors;
} DistanceTask;

typedef struct ClientInfo
{
    int client_id;
    int socket;
    int finished;
    pthread_t thread;
    char address[64];
    struct ClientInfo *next;
} ClientInfo;

int sample_count = 0;
int feature_count = 0;
char **feature_names = NULL;
char target_name[128] = "Outcome";

//data is stored as a flat array: row * feature_count + column
double *raw_data = NULL;
double *normalized_data = NULL;
int *outcomes = NULL;

//min and max of each column, filled by the normalization threads
double *feature_min = NULL;
double *feature_max = NULL;
int *feature_is_binary = NULL;

//cross validation results, written by the fold threads
double *fold_accuracy = NULL;
int total_correct_predictions = 0;
int total_tested_samples = 0;
double overall_accuracy = 0.0;

//mutexes: console output, min/max table, cv results, client list
pthread_mutex_t log_mutex = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t metadata_mutex = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t results_mutex = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t clients_mutex = PTHREAD_MUTEX_INITIALIZER;

//the signal handler uses these two
volatile sig_atomic_t listen_socket = -1;
volatile sig_atomic_t server_running = 1;
ClientInfo *client_list = NULL;
int next_client_id = 1;

//printf that is safe to call from many threads
void server_log(const char *format, ...)
{
    va_list arguments;

    pthread_mutex_lock(&log_mutex);
    va_start(arguments, format);
    vprintf(format, arguments);
    va_end(arguments);
    fflush(stdout);
    pthread_mutex_unlock(&log_mutex);
}

double current_time_seconds(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec + now.tv_nsec / 1e9;
}

//newton's method, so we do not need the math library
double square_root(double value)
{
    double x, next;
    int i;

    if (value <= 0.0)
        return 0.0;

    x = (value > 1.0) ? value : 1.0;
    for (i = 0; i < 100; i++)
    {
        next = 0.5 * (x + value / x);
        if (next >= x)
            break;
        x = next;
    }
    return x;
}

double euclidean_distance(const double *a, const double *b)
{
    double sum = 0.0, difference;
    int j;

    for (j = 0; j < feature_count; j++)
    {
        difference = a[j] - b[j];
        sum += difference * difference;
    }
    return square_root(sum);
}

//removes spaces and line endings from both ends
void trim(char *text)
{
    int start = 0, end = (int)strlen(text) - 1, i;

    while (text[start] == ' ' || text[start] == '\t' ||
           text[start] == '\r' || text[start] == '\n')
        start++;
    while (end >= start && (text[end] == ' ' || text[end] == '\t' ||
                            text[end] == '\r' || text[end] == '\n'))
        end--;

    for (i = 0; start + i <= end; i++)
        text[i] = text[start + i];
    text[i] = '\0';
}

//returns 1 if the whole text is a valid number
int parse_double(const char *text, double *value)
{
    char *end;
    double result;

    if (text[0] == '\0')
        return 0;

    errno = 0;
    result = strtod(text, &end);
    if (end == text || *end != '\0')
        return 0;
    if (errno == ERANGE)
        return 0;
    if (result != result || result > DBL_MAX || result < -DBL_MAX)
        return 0;

    *value = result;
    return 1;
}

int parse_int(const char *text, long *value)
{
    char *end;
    long result;

    if (text[0] == '\0')
        return 0;

    errno = 0;
    result = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE)
        return 0;

    *value = result;
    return 1;
}

//splits a line at commas. returns the field count, or -1 if it is too long
int split_csv_line(char *line, char **fields, int max_fields)
{
    int count = 0;
    char *cursor = line;

    while (1)
    {
        char *comma = strchr(cursor, ',');

        if (count >= max_fields)
            return -1;
        if (comma != NULL)
            *comma = '\0';

        trim(cursor);
        if ((int)strlen(cursor) >= STRING_BUFFER_LIMIT)
            return -1;
        fields[count++] = cursor;

        if (comma == NULL)
            break;
        cursor = comma + 1;
    }
    return count;
}

//merge sort by distance, smallest first
void merge_sort_neighbors(Neighbor *items, Neighbor *buffer, int left, int right)
{
    int middle, i, j, k;

    if (right - left <= 1)
        return;

    middle = (left + right) / 2;
    merge_sort_neighbors(items, buffer, left, middle);
    merge_sort_neighbors(items, buffer, middle, right);

    i = left;
    j = middle;
    k = left;
    while (i < middle && j < right)
    {
        if (items[i].distance <= items[j].distance)
            buffer[k++] = items[i++];
        else
            buffer[k++] = items[j++];
    }
    while (i < middle)
        buffer[k++] = items[i++];
    while (j < right)
        buffer[k++] = items[j++];

    for (k = left; k < right; k++)
        items[k] = buffer[k];
}

double normalize_value(double value, int column)
{
    double range = feature_max[column] - feature_min[column];

    //constant column: avoid division by zero
    if (range == 0.0)
        return 0.0;
    return (value - feature_min[column]) / range;
}

void free_dataset(void)
{
    int j;

    if (feature_names != NULL)
    {
        for (j = 0; j < feature_count; j++)
            free(feature_names[j]);
        free(feature_names);
    }
    free(raw_data);
    free(normalized_data);
    free(outcomes);
    free(feature_min);
    free(feature_max);
    free(feature_is_binary);
    free(fold_accuracy);
}

int load_dataset(const char *file_name)
{
    FILE *file;
    char *line;
    char **fields;
    int line_size, column_count, field_count, line_number = 1;
    int skipped_lines = 0, j;

    server_log("[SERVER] Checking dataset \"%s\"...\n", file_name);

    file = fopen(file_name, "r");
    if (file == NULL)
    {
        if (errno == ENOENT)
            server_log("ERROR: Dataset file \"%s\" not found!\n", file_name);
        else
            server_log("ERROR: Dataset file \"%s\" could not be opened!\n", file_name);
        return 0;
    }

    line_size = (MAX_FEATURES + 1) * (STRING_BUFFER_LIMIT + 1) + 2;
    line = (char *)malloc(line_size);
    fields = (char **)malloc((MAX_FEATURES + 1) * sizeof(char *));
    if (line == NULL || fields == NULL)
    {
        server_log("ERROR: Not enough memory to read the dataset!\n");
        free(line);
        free(fields);
        fclose(file);
        return 0;
    }

    if (fgets(line, line_size, file) == NULL)
    {
        server_log("ERROR: Dataset file \"%s\" is empty!\n", file_name);
        free(line);
        free(fields);
        fclose(file);
        return 0;
    }

    column_count = split_csv_line(line, fields, MAX_FEATURES + 1);
    if (column_count < 2)
    {
        server_log("ERROR: Header must have at least 2 columns and at most %d input columns!\n",
                   MAX_FEATURES);
        free(line);
        free(fields);
        fclose(file);
        return 0;
    }

    //the last column is the target, the others are input features
    feature_count = column_count - 1;
    feature_names = (char **)calloc(feature_count, sizeof(char *));
    raw_data = (double *)malloc((size_t)MAX_SAMPLES * feature_count * sizeof(double));
    outcomes = (int *)malloc((size_t)MAX_SAMPLES * sizeof(int));
    feature_min = (double *)malloc(feature_count * sizeof(double));
    feature_max = (double *)malloc(feature_count * sizeof(double));
    feature_is_binary = (int *)malloc(feature_count * sizeof(int));
    if (feature_names == NULL || raw_data == NULL || outcomes == NULL ||
        feature_min == NULL || feature_max == NULL || feature_is_binary == NULL)
    {
        server_log("ERROR: Not enough memory for the dataset!\n");
        free(line);
        free(fields);
        fclose(file);
        return 0;
    }

    for (j = 0; j < feature_count; j++)
    {
        feature_names[j] = (char *)malloc(STRING_BUFFER_LIMIT);
        strncpy(feature_names[j], fields[j], STRING_BUFFER_LIMIT - 1);
        feature_names[j][STRING_BUFFER_LIMIT - 1] = '\0';
    }
    strncpy(target_name, fields[feature_count], sizeof(target_name) - 1);

    while (fgets(line, line_size, file) != NULL)
    {
        int valid = 1;
        double value;
        long label;
        size_t length = strlen(line);

        line_number++;

        //line is longer than the buffer: skip the rest of it
        if (length == (size_t)line_size - 1 && line[length - 1] != '\n')
        {
            int c;
            while ((c = fgetc(file)) != '\n' && c != EOF)
                ;
            server_log("[WARNING] Line %d is too long, skipped.\n", line_number);
            skipped_lines++;
            continue;
        }

        trim(line);
        if (line[0] == '\0')
            continue;

        field_count = split_csv_line(line, fields, column_count);
        if (field_count != column_count)
        {
            server_log("[WARNING] Line %d has a wrong number of fields, skipped.\n", line_number);
            skipped_lines++;
            continue;
        }

        if (sample_count >= MAX_SAMPLES)
        {
            server_log("ERROR: Dataset has more than MAX_SAMPLES (%d) records!\n", MAX_SAMPLES);
            free(line);
            free(fields);
            fclose(file);
            return 0;
        }

        for (j = 0; j < feature_count && valid; j++)
        {
            if (!parse_double(fields[j], &value))
                valid = 0;
            else
            {
                //in the given csv some pedigree values lost "0." (627 means 0.627),
                //so a pedigree value without a dot is divided by 1000
                if (strcmp(feature_names[j], "DiabetesPedigreeFunction") == 0 &&
                    strchr(fields[j], '.') == NULL)
                    value = value / 1000.0;
                raw_data[sample_count * feature_count + j] = value;
            }
        }

        if (valid && (!parse_int(fields[feature_count], &label) || (label != 0 && label != 1)))
            valid = 0;

        if (!valid)
        {
            server_log("[WARNING] Line %d has an empty or non-numeric value, skipped.\n", line_number);
            skipped_lines++;
            continue;
        }

        outcomes[sample_count] = (int)label;
        sample_count++;
    }

    free(line);
    free(fields);
    fclose(file);

    if (sample_count == 0)
    {
        server_log("ERROR: No valid records found in \"%s\"!\n", file_name);
        return 0;
    }

    for (j = 0; j < feature_count; j++)
    {
        int i;
        //a column that only has 0 and 1 values is marked as binary
        feature_is_binary[j] = 1;
        for (i = 0; i < sample_count; i++)
        {
            double v = raw_data[i * feature_count + j];
            if (v != 0.0 && v != 1.0)
            {
                feature_is_binary[j] = 0;
                break;
            }
        }
    }

    server_log("[OK] %d records, %d columns loaded.", sample_count, column_count);
    if (skipped_lines > 0)
        server_log(" (%d malformed lines skipped)", skipped_lines);
    server_log("\n");
    server_log("[SERVER] Column types: %d numeric input columns, target \"%s\" is categorical (0/1) and will not be normalized.\n",
               feature_count, target_name);
    for (j = 0; j < feature_count; j++)
        if (feature_is_binary[j])
            server_log("[INFO] Input column \"%s\" only contains 0/1 values.\n", feature_names[j]);

    return 1;
}

//each thread normalizes its own column
void *normalize_column_thread(void *param)
{
    NormalizationTask *task = (NormalizationTask *)param;
    int column, i;

    //if there are more columns than threads, a thread takes every thread_count-th column
    for (column = task->thread_id; column < feature_count; column += task->thread_count)
    {
        double minimum = raw_data[column];
        double maximum = raw_data[column];

        for (i = 1; i < sample_count; i++)
        {
            double v = raw_data[i * feature_count + column];
            if (v < minimum)
                minimum = v;
            if (v > maximum)
                maximum = v;
        }

        //save min and max in the shared table
        pthread_mutex_lock(&metadata_mutex);
        feature_min[column] = minimum;
        feature_max[column] = maximum;
        pthread_mutex_unlock(&metadata_mutex);

        for (i = 0; i < sample_count; i++)
        {
            double v = raw_data[i * feature_count + column];
            if (maximum == minimum)
                normalized_data[i * feature_count + column] = 0.0;
            else
                normalized_data[i * feature_count + column] = (v - minimum) / (maximum - minimum);
        }

        if (maximum == minimum)
            server_log("[Thread %d] %-25s: min=%.2f, max=%.2f -> WARNING: constant column, all values set to 0.0.\n",
                       task->thread_id, feature_names[column], minimum, maximum);
        else
            server_log("[Thread %d] %-25s: min=%.2f, max=%.2f -> Normalized. (tid=%lu)\n",
                       task->thread_id, feature_names[column], minimum, maximum,
                       (unsigned long)pthread_self());
    }

    pthread_exit(NULL);
}

int normalize_dataset(void)
{
    pthread_t *threads;
    NormalizationTask *tasks;
    int thread_count, i, created = 0;
    double start_time;

    normalized_data = (double *)malloc((size_t)sample_count * feature_count * sizeof(double));
    if (normalized_data == NULL)
    {
        server_log("ERROR: Not enough memory for normalization!\n");
        return 0;
    }

    thread_count = feature_count;
    if (thread_count > PREPROC_THREAD_LIMIT)
        thread_count = PREPROC_THREAD_LIMIT;

    threads = (pthread_t *)malloc(thread_count * sizeof(pthread_t));
    tasks = (NormalizationTask *)malloc(thread_count * sizeof(NormalizationTask));
    if (threads == NULL || tasks == NULL)
    {
        server_log("ERROR: Not enough memory for normalization threads!\n");
        free(threads);
        free(tasks);
        return 0;
    }

    server_log("[SERVER] Spawning %d attribute normalization threads...\n", thread_count);
    start_time = current_time_seconds();

    for (i = 0; i < thread_count; i++)
    {
        tasks[i].thread_id = i;
        tasks[i].thread_count = thread_count;
        if (pthread_create(&threads[i], NULL, normalize_column_thread, &tasks[i]) != 0)
        {
            server_log("ERROR: Could not create normalization thread %d!\n", i);
            break;
        }
        created++;
    }

    for (i = 0; i < created; i++)
        pthread_join(threads[i], NULL);

    free(threads);
    free(tasks);

    if (created != thread_count)
        return 0;

    server_log("[SERVER] All preprocessing threads joined. (%.4f s)\n",
               current_time_seconds() - start_time);
    return 1;
}

int save_normalized_dataset(const char *file_name)
{
    FILE *file = fopen(file_name, "w");
    int i, j;

    if (file == NULL)
    {
        server_log("ERROR: Could not create \"%s\"!\n", file_name);
        return 0;
    }

    for (j = 0; j < feature_count; j++)
        fprintf(file, "%s,", feature_names[j]);
    fprintf(file, "%s\n", target_name);

    for (i = 0; i < sample_count; i++)
    {
        for (j = 0; j < feature_count; j++)
            fprintf(file, "%.6f,", normalized_data[i * feature_count + j]);
        fprintf(file, "%d\n", outcomes[i]);
    }

    fclose(file);
    server_log("[SERVER] Normalized dataset is saved as \"%s\".\n", file_name);
    return 1;
}

//tests one fold against all the other folds
void *fold_thread(void *param)
{
    FoldTask *task = (FoldTask *)param;
    int training_count = sample_count - (task->test_end - task->test_start);
    int test_count = task->test_end - task->test_start;
    int k = task->k;
    int correct = 0, t, i, n;
    double accuracy;
    Neighbor *neighbors, *buffer;

    if (k > training_count)
        k = training_count;

    neighbors = (Neighbor *)malloc(training_count * sizeof(Neighbor));
    buffer = (Neighbor *)malloc(training_count * sizeof(Neighbor));
    if (neighbors == NULL || buffer == NULL)
    {
        server_log("[Fold Thread %d] ERROR: Not enough memory!\n", task->fold_id);
        free(neighbors);
        free(buffer);
        pthread_exit(NULL);
    }

    //the data is only read here, so no lock is needed
    for (t = task->test_start; t < task->test_end; t++)
    {
        const double *test_row = &normalized_data[t * feature_count];
        int diabetic_neighbors = 0, predicted;

        n = 0;
        for (i = 0; i < sample_count; i++)
        {
            //skip the records of the test fold
            if (i >= task->test_start && i < task->test_end)
                continue;
            neighbors[n].distance = euclidean_distance(test_row, &normalized_data[i * feature_count]);
            neighbors[n].outcome = outcomes[i];
            neighbors[n].index = i;
            n++;
        }

        merge_sort_neighbors(neighbors, buffer, 0, n);
        for (i = 0; i < k; i++)
            diabetic_neighbors += neighbors[i].outcome;

        //probability >= 50% means class 1
        predicted = (2 * diabetic_neighbors >= k) ? 1 : 0;
        if (predicted == outcomes[t])
            correct++;
    }

    accuracy = 100.0 * correct / test_count;

    //write the shared results under the lock
    pthread_mutex_lock(&results_mutex);
    fold_accuracy[task->fold_id] = accuracy;
    total_correct_predictions += correct;
    total_tested_samples += test_count;
    pthread_mutex_unlock(&results_mutex);

    server_log("[Fold Thread %d] Testing samples [%d..%d] -> Accuracy: %.2f%% (%d/%d correct)\n",
               task->fold_id, task->test_start, task->test_end - 1, accuracy, correct, test_count);

    free(neighbors);
    free(buffer);
    pthread_exit(NULL);
}

int run_cross_validation(int k)
{
    pthread_t *threads;
    FoldTask *tasks;
    int base_size, extra, start = 0, i, created = 0;
    double accuracy_sum = 0.0, start_time;

    if (sample_count < CV_FOLDS)
    {
        server_log("ERROR: At least %d records are needed for %d-Fold Cross Validation!\n",
                   CV_FOLDS, CV_FOLDS);
        return 0;
    }

    fold_accuracy = (double *)calloc(CV_FOLDS, sizeof(double));
    threads = (pthread_t *)malloc(CV_FOLDS * sizeof(pthread_t));
    tasks = (FoldTask *)malloc(CV_FOLDS * sizeof(FoldTask));
    if (fold_accuracy == NULL || threads == NULL || tasks == NULL)
    {
        server_log("ERROR: Not enough memory for cross validation!\n");
        free(threads);
        free(tasks);
        return 0;
    }

    //near-equal folds: the first (n % folds) folds get one extra record
    base_size = sample_count / CV_FOLDS;
    extra = sample_count % CV_FOLDS;

    server_log("[SERVER] Starting %d-Fold Cross Validation (k=%d) with %d threads...\n",
               CV_FOLDS, k, CV_FOLDS);
    start_time = current_time_seconds();

    for (i = 0; i < CV_FOLDS; i++)
    {
        int size = base_size + (i < extra ? 1 : 0);

        tasks[i].fold_id = i;
        tasks[i].test_start = start;
        tasks[i].test_end = start + size;
        tasks[i].k = k;
        start += size;

        if (pthread_create(&threads[i], NULL, fold_thread, &tasks[i]) != 0)
        {
            server_log("ERROR: Could not create fold thread %d!\n", i);
            break;
        }
        created++;
    }

    for (i = 0; i < created; i++)
        pthread_join(threads[i], NULL);

    free(threads);
    free(tasks);

    if (created != CV_FOLDS)
        return 0;

    for (i = 0; i < CV_FOLDS; i++)
        accuracy_sum += fold_accuracy[i];
    overall_accuracy = accuracy_sum / CV_FOLDS;

    server_log("[SERVER] %d-Fold Cross Validation Completed. Overall Accuracy: %.2f%% (%.4f s)\n",
               CV_FOLDS, overall_accuracy, current_time_seconds() - start_time);
    return 1;
}

//sends the whole text. returns -1 if the client is gone
int send_text(int socket, const char *text)
{
    size_t total = 0, length = strlen(text);

    while (total < length)
    {
        ssize_t sent = send(socket, text + total, length - total, MSG_NOSIGNAL);
        if (sent <= 0)
            return -1;
        total += (size_t)sent;
    }
    return 0;
}

int send_format(int socket, const char *format, ...)
{
    char message[1024];
    va_list arguments;

    va_start(arguments, format);
    vsnprintf(message, sizeof(message), format, arguments);
    va_end(arguments);
    return send_text(socket, message);
}

//reads one line from the client.
//returns 1 for a line, 0 if it was too long. -1 if the client disconnected
int receive_line(int socket, char *buffer, int size)
{
    int length = 0, too_long = 0;
    unsigned char c;

    while (1)
    {
        ssize_t received = recv(socket, &c, 1, 0);
        if (received <= 0)
            return -1;

        //telnet command (iac): skip the 2 bytes after it
        if (c == 255)
        {
            unsigned char skip[2];
            if (recv(socket, skip, 2, MSG_WAITALL) <= 0)
                return -1;
            continue;
        }
        if (c == '\n')
            break;
        if (c == '\r' || c == '\0')
            continue;

        //keep reading to the end of the line, but drop the extra characters
        if (length < size - 1)
            buffer[length++] = (char)c;
        else
            too_long = 1;
    }

    buffer[length] = '\0';
    trim(buffer);
    return too_long ? 0 : 1;
}

void format_bound(double value, char *text, int size)
{
    snprintf(text, size, "%g", value);
}

//computes the distances for one part of the dataset
void *distance_worker(void *param)
{
    DistanceTask *task = (DistanceTask *)param;
    int i;

    for (i = task->start; i < task->end; i++)
    {
        task->neighbors[i].distance = euclidean_distance(task->query, &normalized_data[i * feature_count]);
        task->neighbors[i].outcome = outcomes[i];
        task->neighbors[i].index = i;
    }

    server_log("[Client %d][Distance Worker %d] records [%d..%d] done.\n",
               task->client_id, task->worker_id, task->start, task->end - 1);
    pthread_exit(NULL);
}

//splits the records between worker threads.
//each worker writes its own part, so no lock is needed
int compute_all_distances(int client_id, const double *query, Neighbor *neighbors)
{
    pthread_t threads[16];
    DistanceTask tasks[16];
    int worker_count = DISTANCE_THREAD_COUNT, chunk, i, created = 0;

    if (worker_count > 16)
        worker_count = 16;
    if (worker_count > sample_count)
        worker_count = sample_count;

    chunk = (sample_count + worker_count - 1) / worker_count;
    for (i = 0; i < worker_count; i++)
    {
        tasks[i].worker_id = i;
        tasks[i].client_id = client_id;
        tasks[i].start = i * chunk;
        tasks[i].end = (i + 1) * chunk;
        if (tasks[i].end > sample_count)
            tasks[i].end = sample_count;
        tasks[i].query = query;
        tasks[i].neighbors = neighbors;

        if (pthread_create(&threads[i], NULL, distance_worker, &tasks[i]) != 0)
            break;
        created++;
    }

    for (i = 0; i < created; i++)
        pthread_join(threads[i], NULL);

    //if a thread could not be created, do its part here
    for (i = created; i < worker_count; i++)
    {
        int r;
        for (r = tasks[i].start; r < tasks[i].end; r++)
        {
            neighbors[r].distance = euclidean_distance(query, &normalized_data[r * feature_count]);
            neighbors[r].outcome = outcomes[r];
            neighbors[r].index = r;
        }
    }
    return 1;
}

int ask_for_k(ClientInfo *client, long *k)
{
    char input[256];
    int status;

    while (1)
    {
        if (send_format(client->socket, "Enter number of nearest neighbors k (1 - %d):\r\n> ",
                        sample_count) < 0)
            return -1;

        status = receive_line(client->socket, input,
                              STRING_BUFFER_LIMIT < (int)sizeof(input) ? STRING_BUFFER_LIMIT : (int)sizeof(input));
        if (status < 0)
            return -1;

        if (status == 0)
            send_format(client->socket, "ERROR: Input is too long (max %d characters). Please try again.\r\n",
                        STRING_BUFFER_LIMIT - 1);
        else if (input[0] == '\0')
            send_text(client->socket, "ERROR: k cannot be empty. Please try again.\r\n");
        else if (!parse_int(input, k))
            send_format(client->socket, "ERROR: \"%s\" is not a valid integer. Please try again.\r\n", input);
        else if (*k < 1 || *k > sample_count)
            send_format(client->socket, "ERROR: k must be between 1 and %d. Please try again.\r\n", sample_count);
        else
            return 1;

        server_log("[Client %d] Invalid k input rejected: \"%s\"\n", client->client_id, input);
    }
}

int ask_for_feature(ClientInfo *client, int column, double *value)
{
    char input[256], min_text[64], max_text[64];
    int status;

    format_bound(feature_min[column], min_text, sizeof(min_text));
    format_bound(feature_max[column], max_text, sizeof(max_text));

    while (1)
    {
        if (send_format(client->socket, "%s (%s - %s):\r\n> ",
                        feature_names[column], min_text, max_text) < 0)
            return -1;

        status = receive_line(client->socket, input,
                              STRING_BUFFER_LIMIT < (int)sizeof(input) ? STRING_BUFFER_LIMIT : (int)sizeof(input));
        if (status < 0)
            return -1;

        if (status == 0)
            send_format(client->socket, "ERROR: Input is too long (max %d characters). Please try again.\r\n",
                        STRING_BUFFER_LIMIT - 1);
        else if (input[0] == '\0')
            send_format(client->socket, "ERROR: %s cannot be empty. Please try again.\r\n",
                        feature_names[column]);
        else if (!parse_double(input, value))
            send_format(client->socket, "ERROR: \"%s\" is not a valid number. Please try again.\r\n", input);
        else if (*value < feature_min[column] || *value > feature_max[column])
            send_format(client->socket, "ERROR: %s must be between %s and %s. Please try again.\r\n",
                        feature_names[column], min_text, max_text);
        else
            return 1;

        server_log("[Client %d] Invalid %s input rejected: \"%s\"\n",
                   client->client_id, feature_names[column], input);
    }
}

//runs one full prediction. returns -1 if the client disconnects
int handle_prediction(ClientInfo *client)
{
    double *raw_query = NULL, *query = NULL;
    Neighbor *neighbors = NULL, *buffer = NULL;
    char line[4096];
    long k;
    int j, i, diabetic_neighbors = 0, result = 1, length;
    double probability, start_time;

    raw_query = (double *)malloc(feature_count * sizeof(double));
    query = (double *)malloc(feature_count * sizeof(double));
    neighbors = (Neighbor *)malloc(sample_count * sizeof(Neighbor));
    buffer = (Neighbor *)malloc(sample_count * sizeof(Neighbor));
    if (raw_query == NULL || query == NULL || neighbors == NULL || buffer == NULL)
    {
        send_text(client->socket, "ERROR: Server is out of memory.\r\n");
        result = -1;
        goto cleanup;
    }

    if (ask_for_k(client, &k) < 0)
    {
        result = -1;
        goto cleanup;
    }

    if (send_text(client->socket, "Enter patient attributes within valid dataset bounds.\r\n") < 0)
    {
        result = -1;
        goto cleanup;
    }
    for (j = 0; j < feature_count; j++)
    {
        if (ask_for_feature(client, j, &raw_query[j]) < 0)
        {
            result = -1;
            goto cleanup;
        }
    }

    length = snprintf(line, sizeof(line), "\r\nNormalized Input Vector:\r\n[");
    for (j = 0; j < feature_count; j++)
    {
        query[j] = normalize_value(raw_query[j], j);
        if (length < (int)sizeof(line))
            length += snprintf(line + length, sizeof(line) - length, "%s%.4f",
                               (j > 0) ? ", " : "", query[j]);
    }
    if (length < (int)sizeof(line))
        snprintf(line + length, sizeof(line) - length, "]\r\n");
    send_text(client->socket, line);

    send_format(client->socket, "Calculating %dD Euclidean Distances across %d records...\r\n\r\n",
                feature_count, sample_count);
    server_log("[Client %d] Prediction request: k=%ld, computing distances with %d worker threads...\n",
               client->client_id, k, DISTANCE_THREAD_COUNT);
    start_time = current_time_seconds();

    //distances in parallel, then sort
    compute_all_distances(client->client_id, query, neighbors);
    merge_sort_neighbors(neighbors, buffer, 0, sample_count);

    send_format(client->socket, "Top %ld Nearest Neighbors:\r\n", k);
    for (i = 0; i < k; i++)
    {
        diabetic_neighbors += neighbors[i].outcome;
        if (i < MAX_PRINTED_NEIGHBORS)
            send_format(client->socket, " #%d Distance: %.4f | Outcome: %d (%s)\r\n",
                        i + 1, neighbors[i].distance, neighbors[i].outcome,
                        neighbors[i].outcome ? "Diabetic" : "Non-Diabetic");
    }
    if (k > MAX_PRINTED_NEIGHBORS)
        send_format(client->socket, " ... (%ld more neighbors not listed)\r\n", k - MAX_PRINTED_NEIGHBORS);

    probability = 100.0 * diabetic_neighbors / k;
    send_format(client->socket,
                "\r\nDIABETES PREDICTION RESULTS:\r\n"
                "Diabetic Neighbors: %d / %ld\r\n"
                "Calculated Diabetes Probability: %.2f%%\r\n\r\n",
                diabetic_neighbors, k, probability);

    server_log("[Client %d] Result: %d / %ld diabetic neighbors -> %.2f%% (%.4f s)\n",
               client->client_id, diabetic_neighbors, k, probability,
               current_time_seconds() - start_time);

cleanup:
    free(raw_query);
    free(query);
    free(neighbors);
    free(buffer);
    return result;
}

//serves one telnet client from start to end
void *client_thread(void *param)
{
    ClientInfo *client = (ClientInfo *)param;
    char answer[256];
    int status;

    server_log("[Client %d] Handler thread started for %s (tid=%lu)\n",
               client->client_id, client->address, (unsigned long)pthread_self());

    if (send_format(client->socket,
                    "\r\nWELCOME TO DIABETES PROBABILITY PREDICTION SERVER\r\n"
                    "Dataset: %s (%d records | %d-Fold CV Accuracy: %.2f%%)\r\n\r\n",
                    DATASET_FILE_NAME, sample_count, CV_FOLDS, overall_accuracy) < 0)
        goto finish;

    while (1)
    {
        if (handle_prediction(client) < 0)
            break;

        if (send_text(client->socket, "Do you want to perform another prediction? (y/N):\r\n> ") < 0)
            break;
        status = receive_line(client->socket, answer, sizeof(answer));
        if (status < 0)
            break;

        if (status == 1 && (strcmp(answer, "y") == 0 || strcmp(answer, "Y") == 0))
        {
            send_text(client->socket, "\r\n");
            continue;
        }

        send_text(client->socket,
                  "\r\nThank you for using DIABETES PROBABILITY PREDICTION SERVER!\r\nGood Bye!\r\n");
        server_log("[Client %d] Session finished by the user.\n", client->client_id);
        break;
    }

finish:
    server_log("[Client %d] Disconnected.\n", client->client_id);

    //the main thread closes the socket after pthread_join
    shutdown(client->socket, SHUT_RDWR);

    pthread_mutex_lock(&clients_mutex);
    client->finished = 1;
    pthread_mutex_unlock(&clients_mutex);

    pthread_exit(NULL);
}

//joins and frees the finished client threads.
//with wait_all = 1 every client is disconnected (used at shutdown)
void reap_clients(int wait_all)
{
    ClientInfo *current, *previous = NULL, *next;

    pthread_mutex_lock(&clients_mutex);
    current = client_list;
    while (current != NULL)
    {
        next = current->next;
        if (wait_all || current->finished)
        {
            if (previous == NULL)
                client_list = next;
            else
                previous->next = next;

            pthread_mutex_unlock(&clients_mutex);
            //shutdown wakes up a client that is blocked in recv()
            if (wait_all)
                shutdown(current->socket, SHUT_RDWR);
            pthread_join(current->thread, NULL);
            close(current->socket);
            free(current);
            pthread_mutex_lock(&clients_mutex);
        }
        else
        {
            previous = current;
        }
        current = next;
    }
    pthread_mutex_unlock(&clients_mutex);
}

//ctrl+c handler (stops the accept)
void handle_signal(int signal_number)
{
    //a signal handler must not change errno
    int saved_errno = errno;

    (void)signal_number;
    server_running = 0;
    if (listen_socket >= 0)
        shutdown(listen_socket, SHUT_RDWR);
    errno = saved_errno;
}

int start_server(void)
{
    struct sockaddr_in server;
    int option = 1, attempt, port;

    listen_socket = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_socket == -1)
    {
        server_log("ERROR: Could not create socket!\n");
        return 0;
    }

    //allow a quick restart when the old port is in time_wait
    setsockopt(listen_socket, SOL_SOCKET, SO_REUSEADDR, &option, sizeof(option));

    memset(&server, 0, sizeof(server));
    server.sin_family = AF_INET;
    server.sin_addr.s_addr = INADDR_ANY;

    //try PORT_NUMBER, then the next ports if it is busy
    for (attempt = 0; attempt < PORT_RETRY_LIMIT; attempt++)
    {
        port = PORT_NUMBER + attempt;
        server.sin_port = htons(port);
        if (bind(listen_socket, (struct sockaddr *)&server, sizeof(server)) == 0)
            break;
        server_log("[WARNING] Port %d is busy, trying port %d...\n", port, port + 1);
    }
    if (attempt == PORT_RETRY_LIMIT)
    {
        server_log("ERROR: Bind failed on ports %d - %d!\n",
                   PORT_NUMBER, PORT_NUMBER + PORT_RETRY_LIMIT - 1);
        close(listen_socket);
        listen_socket = -1;
        return 0;
    }
    PORT_NUMBER = port;

    if (listen(listen_socket, LISTEN_BACKLOG) < 0)
    {
        server_log("ERROR: Listen failed!\n");
        close(listen_socket);
        listen_socket = -1;
        return 0;
    }

    server_log("[SERVER] Listening on port %d... Waiting for telnet client...\n", PORT_NUMBER);
    server_log("[SERVER] (Press Ctrl+C to stop the server)\n");
    return 1;
}

//accept loop: one thread for each client
void run_server(void)
{
    struct sockaddr_in client_address;
    socklen_t address_length;
    sigset_t block_set, old_set;
    int new_socket;

    sigemptyset(&block_set);
    sigaddset(&block_set, SIGINT);

    while (server_running)
    {
        address_length = sizeof(client_address);
        new_socket = accept(listen_socket, (struct sockaddr *)&client_address, &address_length);

        //join the clients that already left
        reap_clients(0);

        if (new_socket < 0)
        {
            if (!server_running)
                break;
            if (errno == EINTR)
                continue;
            server_log("[WARNING] Accept failed, waiting for the next client.\n");
            continue;
        }

        ClientInfo *client = (ClientInfo *)calloc(1, sizeof(ClientInfo));
        if (client == NULL)
        {
            send_text(new_socket, "ERROR: Server is out of memory.\r\n");
            close(new_socket);
            continue;
        }
        client->socket = new_socket;
        client->client_id = next_client_id++;
        snprintf(client->address, sizeof(client->address), "%s:%d",
                 inet_ntoa(client_address.sin_addr), ntohs(client_address.sin_port));

        server_log("[SERVER] Connection accepted from %s -> Client %d\n",
                   client->address, client->client_id);

        //only the main thread should receive ctrl+c
        pthread_sigmask(SIG_BLOCK, &block_set, &old_set);

        pthread_mutex_lock(&clients_mutex);
        if (pthread_create(&client->thread, NULL, client_thread, client) != 0)
        {
            pthread_mutex_unlock(&clients_mutex);
            pthread_sigmask(SIG_SETMASK, &old_set, NULL);
            server_log("ERROR: Could not create a thread for Client %d!\n", client->client_id);
            send_text(new_socket, "ERROR: Server could not create a handler. Try again later.\r\n");
            close(new_socket);
            free(client);
            continue;
        }
        client->next = client_list;
        client_list = client;
        pthread_mutex_unlock(&clients_mutex);

        pthread_sigmask(SIG_SETMASK, &old_set, NULL);
    }
}

int main(void)
{
    struct sigaction action;

    //ctrl+c stops the server. sigpipe is ignored so a closed client cannot kill us
    memset(&action, 0, sizeof(action));
    action.sa_handler = handle_signal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = 0;
    sigaction(SIGINT, &action, NULL);
    signal(SIGPIPE, SIG_IGN);

    //step 1: load the dataset
    if (!load_dataset(DATASET_FILE_NAME))
    {
        free_dataset();
        return EXIT_FAILURE;
    }

    //step 2: normalize the columns
    if (!normalize_dataset() || !save_normalized_dataset(NORMALIZED_FILE_NAME))
    {
        free_dataset();
        return EXIT_FAILURE;
    }

    //step 3: 10 fold cross validation
    if (!run_cross_validation(DEFAULT_K))
    {
        free_dataset();
        return EXIT_FAILURE;
    }

    //step 4: serve telnet clients
    if (server_running && start_server())
        run_server();

    //clean exit: disconnect and join all clients, free memory
    server_log("\n[SERVER] Shutting down, closing client connections...\n");
    reap_clients(1);
    if (listen_socket >= 0)
        close(listen_socket);
    free_dataset();
    pthread_mutex_destroy(&log_mutex);
    pthread_mutex_destroy(&metadata_mutex);
    pthread_mutex_destroy(&results_mutex);
    pthread_mutex_destroy(&clients_mutex);
    printf("[SERVER] All threads joined, memory freed. Good Bye!\n");
    return EXIT_SUCCESS;
}
