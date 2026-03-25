#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>

#define DEFAULT_WARMUP 100
#define DEFAULT_ITERS_SMALL 10000
#define DEFAULT_ITERS_LARGE 1000
#define LARGE_MSG_THRESHOLD (1 << 15)   /* 32 KiB */
#define MAX_MSG_SIZE (1 << 22)          /* 4 MiB */
#define MAX_SIZES 64                    /* maximum user-supplied sizes */

typedef struct {
    size_t size;
    double latency_us;
    double uni_gbps;
    double bidi_gbps;
} result_t;

static double now_sec(void) {
    return MPI_Wtime();
}

static void fill_buffer(char *buf, size_t n, int seed) {
    for (size_t i = 0; i < n; i++) {
        buf[i] = (char)((i + seed) & 0xFF);
    }
}

static int iterations_for_size(size_t size) {
    return (size < LARGE_MSG_THRESHOLD) ? DEFAULT_ITERS_SMALL : DEFAULT_ITERS_LARGE;
}

/* Ping-pong latency: half round-trip time */
static double measure_latency_us(char *sendbuf, char *recvbuf, size_t size, int warmup, int iters, int rank) {
    MPI_Barrier(MPI_COMM_WORLD);

    for (int i = 0; i < warmup; i++) {
        if (rank == 0) {
            MPI_Send(sendbuf, (int)size, MPI_CHAR, 1, 100, MPI_COMM_WORLD);
            MPI_Recv(recvbuf, (int)size, MPI_CHAR, 1, 101, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        } else if (rank == 1) {
            MPI_Recv(recvbuf, (int)size, MPI_CHAR, 0, 100, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Send(sendbuf, (int)size, MPI_CHAR, 0, 101, MPI_COMM_WORLD);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = now_sec();

    for (int i = 0; i < iters; i++) {
        if (rank == 0) {
            MPI_Send(sendbuf, (int)size, MPI_CHAR, 1, 200, MPI_COMM_WORLD);
            MPI_Recv(recvbuf, (int)size, MPI_CHAR, 1, 201, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        } else if (rank == 1) {
            MPI_Recv(recvbuf, (int)size, MPI_CHAR, 0, 200, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Send(sendbuf, (int)size, MPI_CHAR, 0, 201, MPI_COMM_WORLD);
        }
    }

    double t1 = now_sec();
    double local_latency_us = ((t1 - t0) / (double)iters) * 1e6 / 2.0;

    double max_latency_us = 0.0;
    MPI_Reduce(&local_latency_us, &max_latency_us, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    return max_latency_us;
}

/* One-way streaming bandwidth using blocking sends */
static double measure_uni_gbps(char *sendbuf, char *recvbuf, size_t size, int warmup, int iters, int rank) {
    MPI_Barrier(MPI_COMM_WORLD);

    for (int i = 0; i < warmup; i++) {
        if (rank == 0) {
            MPI_Send(sendbuf, (int)size, MPI_CHAR, 1, 300, MPI_COMM_WORLD);
        } else if (rank == 1) {
            MPI_Recv(recvbuf, (int)size, MPI_CHAR, 0, 300, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = now_sec();

    for (int i = 0; i < iters; i++) {
        if (rank == 0) {
            MPI_Send(sendbuf, (int)size, MPI_CHAR, 1, 301, MPI_COMM_WORLD);
        } else if (rank == 1) {
            MPI_Recv(recvbuf, (int)size, MPI_CHAR, 0, 301, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }

    double t1 = now_sec();
    double elapsed = t1 - t0;

    double max_elapsed = 0.0;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double total_bits = (double)size * (double)iters * 8.0;
        return total_bits / max_elapsed / 1e9;
    }
    return 0.0;
}

/* Full-duplex bandwidth: both ranks send and receive simultaneously */
static double measure_bidi_gbps(char *sendbuf, char *recvbuf, size_t size, int warmup, int iters, int rank) {
    int peer = (rank == 0) ? 1 : 0;
    MPI_Request reqs[2];

    MPI_Barrier(MPI_COMM_WORLD);

    for (int i = 0; i < warmup; i++) {
        MPI_Irecv(recvbuf, (int)size, MPI_CHAR, peer, 400, MPI_COMM_WORLD, &reqs[0]);
        MPI_Isend(sendbuf, (int)size, MPI_CHAR, peer, 400, MPI_COMM_WORLD, &reqs[1]);
        MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = now_sec();

    for (int i = 0; i < iters; i++) {
        MPI_Irecv(recvbuf, (int)size, MPI_CHAR, peer, 401, MPI_COMM_WORLD, &reqs[0]);
        MPI_Isend(sendbuf, (int)size, MPI_CHAR, peer, 401, MPI_COMM_WORLD, &reqs[1]);
        MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
    }

    double t1 = now_sec();
    double elapsed = t1 - t0;

    double max_elapsed = 0.0;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        /* aggregate both directions */
        double total_bits = 2.0 * (double)size * (double)iters * 8.0;
        return total_bits / max_elapsed / 1e9;
    }
    return 0.0;
}

static const char *rating(double pct) {
    if (pct >= 90.0) return "EXCELLENT";
    if (pct >= 75.0) return "GOOD";
    if (pct >= 50.0) return "FAIR";
    return "POOR";
}

static const char *verdict(double uni_eff, double bidi_eff, double min_lat_us) {
    if (uni_eff >= 85.0 && bidi_eff >= 170.0 && min_lat_us < 5.0)
        return "HEALTHY — Fabric at or near expected performance";
    if (uni_eff >= 70.0 && bidi_eff >= 130.0)
        return "USABLE — Performance is decent but worth checking tuning";
    return "DEGRADED — Performance suggests transport/configuration issue";
}

static void print_bar(const char *label, double pct) {
    int width = 50;
    int filled = (int)llround((pct > 100.0 ? 100.0 : pct) / 100.0 * width);

    printf("  %-5s ", label);
    for (int i = 0; i < filled; i++) printf("█");
    for (int i = filled; i < width; i++) printf(" ");
    printf("  %.1f%%\n", pct);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, nprocs;
    char hostname[MPI_MAX_PROCESSOR_NAME];
    int hostlen = 0;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    MPI_Get_processor_name(hostname, &hostlen);

    if (nprocs != 2) {
        if (rank == 0) {
            fprintf(stderr, "ERROR: This benchmark requires exactly 2 MPI ranks.\n");
        }
        MPI_Finalize();
        return 1;
    }

    double link_gbps = 100.0; /* default link rate for uni efficiency */
    int custom_iters = 0;    /* 0 = auto-select based on size */
    int n_sizes = 0;
    size_t msg_sizes[MAX_SIZES];

    /* Parse arguments: <link_gbps> [--sizes s1,s2,...] [--iters N] */
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "--sizes") == 0 && a + 1 < argc) {
            a++;
            char *tok = strtok(argv[a], ",");
            while (tok && n_sizes < MAX_SIZES) {
                size_t s = (size_t)atol(tok);
                if (s > 0 && s <= MAX_MSG_SIZE) {
                    msg_sizes[n_sizes++] = s;
                }
                tok = strtok(NULL, ",");
            }
        } else if (strcmp(argv[a], "--iters") == 0 && a + 1 < argc) {
            a++;
            custom_iters = atoi(argv[a]);
            if (custom_iters < 1) custom_iters = 0;
        } else {
            double v = atof(argv[a]);
            if (v > 0.0) link_gbps = v;
        }
    }

    /* Default sizes if none specified */
    if (n_sizes == 0) {
        size_t defaults[] = {
            1, 2, 4, 8, 16, 32, 64, 256,
            1024, 4096, 16384, 65536, 262144,
            1048576, 4194304
        };
        n_sizes = 15;
        memcpy(msg_sizes, defaults, sizeof(defaults));
    }

    char *sendbuf = (char *)malloc(MAX_MSG_SIZE);
    char *recvbuf = (char *)malloc(MAX_MSG_SIZE);
    if (!sendbuf || !recvbuf) {
        fprintf(stderr, "Rank %d: failed to allocate buffers\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    fill_buffer(sendbuf, MAX_MSG_SIZE, rank);
    memset(recvbuf, 0, MAX_MSG_SIZE);

    result_t *results = NULL;
    if (rank == 0) {
        results = (result_t *)calloc(n_sizes, sizeof(result_t));
    }

    double best_uni = -1.0, best_bidi = -1.0, best_lat = DBL_MAX;
    size_t best_uni_sz = 0, best_bidi_sz = 0, best_lat_sz = 0;

    for (int i = 0; i < n_sizes; i++) {
        size_t sz = msg_sizes[i];
        int iters = custom_iters > 0 ? custom_iters : iterations_for_size(sz);

        double lat_us = measure_latency_us(sendbuf, recvbuf, sz, DEFAULT_WARMUP, iters, rank);
        double uni_gbps = measure_uni_gbps(sendbuf, recvbuf, sz, DEFAULT_WARMUP, iters, rank);
        double bidi_gbps = measure_bidi_gbps(sendbuf, recvbuf, sz, DEFAULT_WARMUP, iters, rank);

        if (rank == 0) {
            results[i].size = sz;
            results[i].latency_us = lat_us;
            results[i].uni_gbps = uni_gbps;
            results[i].bidi_gbps = bidi_gbps;

            if (uni_gbps > best_uni) {
                best_uni = uni_gbps;
                best_uni_sz = sz;
            }
            if (bidi_gbps > best_bidi) {
                best_bidi = bidi_gbps;
                best_bidi_sz = sz;
            }
            if (lat_us < best_lat) {
                best_lat = lat_us;
                best_lat_sz = sz;
            }
        }
    }

    if (rank == 0) {
        char host0[MPI_MAX_PROCESSOR_NAME] = {0};
        char host1[MPI_MAX_PROCESSOR_NAME] = {0};
        if (strcmp(hostname, "") != 0) {
            strncpy(host0, hostname, sizeof(host0)-1);
        }

        MPI_Status st;
        MPI_Recv(host1, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 1, 999, MPI_COMM_WORLD, &st);

        double uni_eff = (best_uni / link_gbps) * 100.0;
        double bidi_eff = (best_bidi / link_gbps) * 100.0;

        printf("╔══════════════════════════════════════════════════════════════════════════╗\n");
        printf("║                         PERFORMANCE SUMMARY                             ║\n");
        printf("╠══════════════════════════════════════════════════════════════════════════╣\n");
        printf("║                                                                          ║\n");
        printf("║  Path:  %-24s → %-24s ║\n", host1, host0);
        printf("║  Link:  %.0f Gb/s                                                          ║\n", link_gbps);
        printf("║  Transport: MPI end-to-end benchmark                                     ║\n");
        printf("║                                                                          ║\n");
        printf("║  Unidirectional Peak:                                                    ║\n");
        printf("║      Bandwidth  : %8.2f Gb/s  (%8.3f GB/s)                         ║\n",
               best_uni, best_uni / 8.0);
        printf("║      Efficiency : %6.1f%%  [%-9s]                                ║\n",
               uni_eff, rating(uni_eff));
        printf("║      Peak at    : %7zu B                                               ║\n",
               best_uni_sz);
        printf("║                                                                          ║\n");
        printf("║  Bidirectional Peak:                                                     ║\n");
        printf("║      Bandwidth  : %8.2f Gb/s  (%8.3f GB/s)                         ║\n",
               best_bidi, best_bidi / 8.0);
        printf("║      Efficiency : %6.1f%%  [%-9s]                                ║\n",
               bidi_eff, rating(bidi_eff));
        printf("║      Peak at    : %7zu B                                               ║\n",
               best_bidi_sz);
        printf("║                                                                          ║\n");
        printf("║  Minimum Latency:                                                        ║\n");
        printf("║      %.2f µs  (at %zu B)                                              ║\n",
               best_lat, best_lat_sz);
        printf("║                                                                          ║\n");
        printf("║  Verdict:  %-58s ║\n", verdict(uni_eff, bidi_eff, best_lat));
        printf("╚══════════════════════════════════════════════════════════════════════════╝\n\n");

        printf("Per-message-size results:\n");
        printf("%12s %16s %18s %18s\n", "Size(B)", "Latency(us)", "Uni(Gb/s)", "Bidi(Gb/s)");
        for (int i = 0; i < n_sizes; i++) {
            printf("%12zu %16.3f %18.3f %18.3f\n",
                   results[i].size,
                   results[i].latency_us,
                   results[i].uni_gbps,
                   results[i].bidi_gbps);
        }

        printf("\nOverall Fabric Efficiency:\n");
        print_bar("Uni", uni_eff);
        print_bar("Bidi", bidi_eff);
        printf("  |0%%       |25%%       |50%%       |75%%       |100%%\n");

        free(results);
    } else {
        MPI_Send(hostname, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, 999, MPI_COMM_WORLD);
    }

    free(sendbuf);
    free(recvbuf);

    MPI_Finalize();
    return 0;
}
