/**
 * =============================================================================
 * Parallel System: MPI + OpenMP Integration
 * =============================================================================
 * Process Layout:
 *   Rank 0  - Master Process (sends data, collects results)
 *   Rank 1  - Integer Worker  (Factorial & Power-of-4 via OpenMP)
 *   Rank 2  - String Worker   (Palindrome, Vowel Count, Reverse via OpenMP)
 *   Rank 3  - File Worker     (Split even/odd indexed lines via OpenMP)
 *   Rank 4  - Matrix Worker   (Matrix operations using Ranks 5-9 as helpers)
 *   Rank 5-9 - Sub-workers    (assist Rank 4 with matrix computation)
 * =============================================================================
 */

#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// Constants & Tags
// ─────────────────────────────────────────────────────────────────────────────
constexpr int MATRIX_SIZE = 50;
constexpr int TOTAL_PROCS = 10;

// MPI message tags
constexpr int TAG_INT_DATA = 100;
constexpr int TAG_STR_DATA = 200;
constexpr int TAG_FILE_DATA = 300;
constexpr int TAG_MAT_DATA = 400;
constexpr int TAG_RESULT_INT = 500;
constexpr int TAG_RESULT_STR = 600;
constexpr int TAG_RESULT_FILE = 700;
constexpr int TAG_RESULT_MAT = 800;
constexpr int TAG_MAT_CHUNK = 900;   // master → sub-workers
constexpr int TAG_MAT_CHUNK_R = 910; // sub-workers → rank-4

// ─────────────────────────────────────────────────────────────────────────────
// Utility helpers
// ─────────────────────────────────────────────────────────────────────────────
void print_matrix(const std::string &label,
                  const std::vector<double> &M,
                  int rows = 6, int cols = 6)
{
    std::cout << label << " (showing " << rows << "x" << cols << " top-left):\n";
    for (int i = 0; i < rows; ++i)
    {
        for (int j = 0; j < cols; ++j)
            std::cout << std::setw(8) << std::fixed << std::setprecision(1)
                      << M[i * MATRIX_SIZE + j];
        std::cout << "\n";
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// RANK 0 – Master Process
// ─────────────────────────────────────────────────────────────────────────────
void master_process()
{
    std::cout << "\n╔══════════════════════════════════════════╗\n";
    std::cout << "║        PARALLEL SYSTEM – MASTER (0)      ║\n";
    std::cout << "╚══════════════════════════════════════════╝\n\n";

    // ── 1. Integer data → Rank 1 ─────────────────────────────────────────────
    int int_value = 12;
    std::cout << "[Master] Sending integer " << int_value << " to Rank 1\n";
    MPI_Send(&int_value, 1, MPI_INT, 1, TAG_INT_DATA, MPI_COMM_WORLD);

    // ── 2. String data → Rank 2 ──────────────────────────────────────────────
    std::string str_data = "racecar";
    int str_len = (int)str_data.size() + 1;
    std::cout << "[Master] Sending string \"" << str_data << "\" to Rank 2\n";
    MPI_Send(&str_len, 1, MPI_INT, 2, TAG_STR_DATA, MPI_COMM_WORLD);
    MPI_Send(str_data.c_str(), str_len, MPI_CHAR, 2, TAG_STR_DATA, MPI_COMM_WORLD);

    // ── 3. File data → Rank 3 ────────────────────────────────────────────────
    // Build a sample input file first
    {
        std::ofstream ofs("input_lines.txt");
        for (int i = 0; i < 20; ++i)
            ofs << "Line " << i << ": The quick brown fox jumps over the lazy dog\n";
    }
    // Read the file into a single buffer and send
    std::ifstream ifs("input_lines.txt", std::ios::binary | std::ios::ate);
    std::streamsize fsize = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<char> fbuf(fsize);
    ifs.read(fbuf.data(), fsize);
    ifs.close();
    int fbuf_len = (int)fsize;
    std::cout << "[Master] Sending file (" << fbuf_len << " bytes) to Rank 3\n";
    MPI_Send(&fbuf_len, 1, MPI_INT, 3, TAG_FILE_DATA, MPI_COMM_WORLD);
    MPI_Send(fbuf.data(), fbuf_len, MPI_CHAR, 3, TAG_FILE_DATA, MPI_COMM_WORLD);

    // ── 4. Two 50×50 matrices → Rank 4 ───────────────────────────────────────
    int mat_elems = MATRIX_SIZE * MATRIX_SIZE;
    std::vector<double> A(mat_elems), B(mat_elems);
    // Fill A with 1..2500, B with 2500..1
    for (int i = 0; i < mat_elems; ++i)
    {
        A[i] = i + 1;
        B[i] = mat_elems - i;
    }
    std::cout << "[Master] Sending two 50×50 matrices to Rank 4\n";
    MPI_Send(A.data(), mat_elems, MPI_DOUBLE, 4, TAG_MAT_DATA, MPI_COMM_WORLD);
    MPI_Send(B.data(), mat_elems, MPI_DOUBLE, 4, TAG_MAT_DATA + 1, MPI_COMM_WORLD);

    // ── Collect results ───────────────────────────────────────────────────────
    std::cout << "\n[Master] Waiting for results...\n\n";

    // From Rank 1
    long long pow4_result;
    MPI_Recv(&pow4_result, 1, MPI_LONG_LONG, 1, TAG_RESULT_INT + 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    // From Rank 2
    int result_len;
    MPI_Recv(&result_len, 1, MPI_INT, 2, TAG_RESULT_STR, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    std::vector<char> str_result_buf(result_len);
    MPI_Recv(str_result_buf.data(), result_len, MPI_CHAR, 2, TAG_RESULT_STR + 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    // From Rank 3
    int file_status;
    MPI_Recv(&file_status, 1, MPI_INT, 3, TAG_RESULT_FILE, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    // From Rank 4 – element-wise sum result
    std::vector<double> mat_result(mat_elems);
    MPI_Recv(mat_result.data(), mat_elems, MPI_DOUBLE, 4, TAG_RESULT_MAT, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    // ── Display results ───────────────────────────────────────────────────────
    std::cout << "╔══════════════════════════════════════════╗\n";
    std::cout << "║              FINAL RESULTS               ║\n";
    std::cout << "╚══════════════════════════════════════════╝\n";

    std::cout << "\n[Rank 1 – Integer Worker]\n";
    std::cout << "  Power Of 4(" << int_value << ")    = " << pow4_result << "\n";

    std::cout << "\n[Rank 2 – String Worker]\n";
    std::cout << "  " << std::string(str_result_buf.data()) << "\n";

    std::cout << "\n[Rank 3 – File Worker]\n";
    std::cout << "  Status: " << (file_status == 0 ? "SUCCESS" : "FAILED") << "\n";
    std::cout << "  Output: even_lines.txt, odd_lines.txt\n";

    std::cout << "\n[Rank 4 – Matrix Worker (element-wise A+B)]\n";
    print_matrix("  Result matrix", mat_result);

    std::cout << "\n[Master] All results collected. System finished.\n\n";
}

// ─────────────────────────────────────────────────────────────────────────────
// RANK 1 – Integer Worker (OpenMP)
// ─────────────────────────────────────────────────────────────────────────────
void integer_worker()
{
    int n;
    MPI_Recv(&n, 1, MPI_INT, 0, TAG_INT_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    std::cout << "[Rank 1] Received integer: " << n << "\n";

    // ── Power of 4 with OpenMP ────────────────────────────────────────────────
    long long pow4 = 1;
#pragma omp parallel for reduction(* : pow4) schedule(static)
    for (int i = 0; i < 4; ++i)
        pow4 *= n;

    std::cout << "[Rank 1] n^" << 4 << " = " << pow4 << "\n";

    MPI_Send(&pow4, 1, MPI_LONG_LONG, 0, TAG_RESULT_INT + 1, MPI_COMM_WORLD);
}

// ─────────────────────────────────────────────────────────────────────────────
// RANK 2 – String Worker (OpenMP)
// ─────────────────────────────────────────────────────────────────────────────
void string_worker()
{
    int str_len;
    MPI_Recv(&str_len, 1, MPI_INT, 0, TAG_STR_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    std::vector<char> buf(str_len);
    MPI_Recv(buf.data(), str_len, MPI_CHAR, 0, TAG_STR_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    std::string s(buf.data());
    std::cout << "[Rank 2] Received string: \"" << s << "\"\n";

    // ── Vowel count with OpenMP ───────────────────────────────────────────────
    int len = (int)s.size();
    int vowel_count = 0;
    std::string vowels = "aeiouAEIOU";
    #pragma omp parallel for reduction(+ : vowel_count) schedule(static)
    for (int i = 0; i < len; ++i)
        if (vowels.find(s[i]) != std::string::npos)
            ++vowel_count;

    std::ostringstream oss;
    oss << "vowels = " << vowel_count;
    std::string result = oss.str();
    int rlen = (int)result.size() + 1;

    std::cout << "[Rank 2] " << result << "\n";
    MPI_Send(&rlen, 1, MPI_INT, 0, TAG_RESULT_STR, MPI_COMM_WORLD);
    MPI_Send(result.c_str(), rlen, MPI_CHAR, 0, TAG_RESULT_STR + 1, MPI_COMM_WORLD);
}

// ─────────────────────────────────────────────────────────────────────────────
// RANK 3 – File Worker (OpenMP)
// ─────────────────────────────────────────────────────────────────────────────
void file_worker()
{
    int fbuf_len;
    MPI_Recv(&fbuf_len, 1, MPI_INT, 0, TAG_FILE_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    std::vector<char> fbuf(fbuf_len + 1, '\0');
    MPI_Recv(fbuf.data(), fbuf_len, MPI_CHAR, 0, TAG_FILE_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    std::cout << "[Rank 3] Received file buffer (" << fbuf_len << " bytes)\n";

    // Split buffer into lines
    std::vector<std::string> lines;
    std::istringstream iss(std::string(fbuf.data()));
    std::string line;
    while (std::getline(iss, line))
        lines.push_back(line);

    int total_lines = (int)lines.size();
    std::vector<std::string> even_lines, odd_lines;
    even_lines.resize(total_lines);
    odd_lines.resize(total_lines);

// Classify lines in parallel (0-indexed: even = 0,2,4,... odd = 1,3,5,...)
#pragma omp parallel for schedule(static)
    for (int i = 0; i < total_lines; ++i)
    {
        if (i % 2 == 0)
            even_lines[i] = lines[i];
        else
            odd_lines[i] = lines[i];
    }

    // Write results sequentially (file I/O not thread-safe without locks)
    std::ofstream even_out("even_lines.txt");
    std::ofstream odd_out("odd_lines.txt");
    for (int i = 0; i < total_lines; ++i)
    {
        if (i % 2 == 0 && !even_lines[i].empty())
            even_out << even_lines[i] << "\n";
        if (i % 2 == 1 && !odd_lines[i].empty())
            odd_out << odd_lines[i] << "\n";
    }
    even_out.close();
    odd_out.close();

    std::cout << "[Rank 3] Written even_lines.txt and odd_lines.txt\n";
    int status = 0;
    MPI_Send(&status, 1, MPI_INT, 0, TAG_RESULT_FILE, MPI_COMM_WORLD);
}

// ─────────────────────────────────────────────────────────────────────────────
// RANK 4 – Matrix Worker (distributes rows to Ranks 5–9)
// ─────────────────────────────────────────────────────────────────────────────
void matrix_worker(int rank)
{
    int mat_elems = MATRIX_SIZE * MATRIX_SIZE;

    // Rank 4 is the coordinator; ranks 5-9 are helpers
    if (rank == 4)
    {
        // ── Receive matrices from master ──────────────────────────────────────
        std::vector<double> A(mat_elems), B(mat_elems);
        MPI_Recv(A.data(), mat_elems, MPI_DOUBLE, 0, TAG_MAT_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(B.data(), mat_elems, MPI_DOUBLE, 0, TAG_MAT_DATA + 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        std::cout << "[Rank 4] Received two 50×50 matrices from master\n";

        // ── Distribute rows to sub-workers 5-9 ───────────────────────────────
        // We distribute A and B rows across 5 sub-workers (ranks 5-9)
        // Each sub-worker gets MATRIX_SIZE/5 = 10 rows
        int rows_per_worker = MATRIX_SIZE / 5; // = 10
        for (int w = 0; w < 5; ++w)
        {
            int dest = 5 + w;
            int row_start = w * rows_per_worker;
            int count = rows_per_worker * MATRIX_SIZE;
            // Send chunk of A and B
            MPI_Send(&row_start, 1, MPI_INT, dest, TAG_MAT_CHUNK, MPI_COMM_WORLD);
            MPI_Send(&count, 1, MPI_INT, dest, TAG_MAT_CHUNK + 1, MPI_COMM_WORLD);
            MPI_Send(A.data() + row_start * MATRIX_SIZE, count, MPI_DOUBLE, dest, TAG_MAT_CHUNK + 2, MPI_COMM_WORLD);
            MPI_Send(B.data() + row_start * MATRIX_SIZE, count, MPI_DOUBLE, dest, TAG_MAT_CHUNK + 3, MPI_COMM_WORLD);
        }

        // ── Gather results from sub-workers ──────────────────────────────────
        std::vector<double> C(mat_elems, 0.0);
        for (int w = 0; w < 5; ++w)
        {
            int src = 5 + w;
            int row_start, count;
            MPI_Recv(&row_start, 1, MPI_INT, src, TAG_MAT_CHUNK_R, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(&count, 1, MPI_INT, src, TAG_MAT_CHUNK_R + 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(C.data() + row_start * MATRIX_SIZE, count, MPI_DOUBLE, src, TAG_MAT_CHUNK_R + 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        std::cout << "[Rank 4] Assembled final matrix result\n";
        MPI_Send(C.data(), mat_elems, MPI_DOUBLE, 0, TAG_RESULT_MAT, MPI_COMM_WORLD);
    }
    else
    {
        // ── Sub-worker: receive chunk, compute A+B element-wise ───────────────
        int row_start, count;
        MPI_Recv(&row_start, 1, MPI_INT, 4, TAG_MAT_CHUNK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&count, 1, MPI_INT, 4, TAG_MAT_CHUNK + 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        std::vector<double> chunkA(count), chunkB(count), chunkC(count);
        MPI_Recv(chunkA.data(), count, MPI_DOUBLE, 4, TAG_MAT_CHUNK + 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(chunkB.data(), count, MPI_DOUBLE, 4, TAG_MAT_CHUNK + 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

// Element-wise addition with OpenMP
#pragma omp parallel for schedule(static)
        for (int i = 0; i < count; ++i)
            chunkC[i] = chunkA[i] + chunkB[i];

        std::cout << "[Rank " << rank << "] Computed " << count
                  << " elements (rows " << row_start
                  << "–" << (row_start + count / MATRIX_SIZE - 1) << ")\n";

        MPI_Send(&row_start, 1, MPI_INT, 4, TAG_MAT_CHUNK_R, MPI_COMM_WORLD);
        MPI_Send(&count, 1, MPI_INT, 4, TAG_MAT_CHUNK_R + 1, MPI_COMM_WORLD);
        MPI_Send(chunkC.data(), count, MPI_DOUBLE, 4, TAG_MAT_CHUNK_R + 2, MPI_COMM_WORLD);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────────────────────────────────────
int main(int argc, char **argv)
{
    // MPI_THREAD_FUNNELED: only the main thread makes MPI calls (safe with OpenMP)
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != TOTAL_PROCS)
    {
        if (rank == 0)
            std::cerr << "ERROR: This program requires exactly "
                      << TOTAL_PROCS << " processes.\n"
                      << "Run with: mpirun -np " << TOTAL_PROCS << " ./parallel_system\n";
        MPI_Finalize();
        return 1;
    }

    // Print OMP info from master
    if (rank == 0)
    {
        std::cout << "OpenMP max threads: " << omp_get_max_threads() << "\n";
        std::cout << "MPI thread support: ";
        switch (provided)
        {
        case MPI_THREAD_SINGLE:
            std::cout << "SINGLE\n";
            break;
        case MPI_THREAD_FUNNELED:
            std::cout << "FUNNELED\n";
            break;
        case MPI_THREAD_SERIALIZED:
            std::cout << "SERIALIZED\n";
            break;
        case MPI_THREAD_MULTIPLE:
            std::cout << "MULTIPLE\n";
            break;
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // Dispatch to correct role
    switch (rank)
    {
    case 0:
        master_process();
        break;
    case 1:
        integer_worker();
        break;
    case 2:
        string_worker();
        break;
    case 3:
        file_worker();
        break;
    default:
        matrix_worker(rank);
        break; // ranks 4-9
    }

    MPI_Finalize();
    return 0;
}
